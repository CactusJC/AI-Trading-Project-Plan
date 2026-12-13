"""Holdout discipline tests (brief A1). Offline, synthetic, no torch."""
import io
import json
import zipfile
from datetime import date, timedelta
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import data as data_mod
from trading_ai_project.backtesting.data import (
    DEV_END,
    HOLDOUT_START,
    append_holdout_log,
    download_klines,
    last_complete_month_end,
    resolve_data_end,
)


def test_dev_and_holdout_do_not_overlap():
    assert DEV_END < HOLDOUT_START
    assert (HOLDOUT_START - DEV_END).days == 1


def test_last_complete_month_end():
    assert last_complete_month_end(date(2026, 12, 13)) == date(2026, 11, 30)
    assert last_complete_month_end(date(2026, 1, 1)) == date(2025, 12, 31)
    assert last_complete_month_end(date(2026, 3, 15)) == date(2026, 2, 28)


def test_dev_end_clamped_without_holdout():
    # Default and over-eager explicit ends both stay in dev territory.
    assert resolve_data_end(None, holdout=False) == (DEV_END, False)
    end, clamped = resolve_data_end(date(2026, 6, 30), holdout=False)
    assert end == DEV_END and clamped


def test_holdout_end_defaults_to_last_complete_month():
    end, clamped = resolve_data_end(None, holdout=True,
                                    today=date(2026, 12, 13))
    assert end == date(2026, 11, 30) and not clamped
    with pytest.raises(ValueError):
        resolve_data_end(date(2025, 12, 31), holdout=True)


def _zip_bytes(rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", "\n".join(rows))
    return buf.getvalue()


def _row(ts_ms, price=100.0):
    return f"{ts_ms},{price},{price},{price},{price},1.0,{ts_ms},0,0,0,0,0"


def test_unpublished_month_404_is_skipped(monkeypatch, tmp_path):
    jan26 = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp() * 1000)

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return _zip_bytes([_row(jan26), _row(jan26 + 86_400_000)])

    def fake_urlopen(url, timeout=60):
        if "2026-02" in url:
            raise HTTPError(url, 404, "not found", None, None)
        return Resp()

    monkeypatch.setattr(data_mod, "urlopen", fake_urlopen)
    df, quality = download_klines(
        "BTCUSDT", "1d", date(2026, 1, 1), date(2026, 2, 28),
        cache_dir=tmp_path, holdout=True)
    assert quality.rows == 2
    assert quality.end < pd.Timestamp("2026-02-01", tz="UTC")


def test_dev_download_never_requests_holdout_months(monkeypatch, tmp_path):
    requested = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            ts = int(pd.Timestamp("2025-12-01", tz="UTC").timestamp() * 1000)
            return _zip_bytes([_row(ts)])

    def fake_urlopen(url, timeout=60):
        requested.append(url)
        return Resp()

    monkeypatch.setattr(data_mod, "urlopen", fake_urlopen)
    # Even asking for 2026 explicitly must clamp in dev mode.
    download_klines("BTCUSDT", "1d", date(2025, 12, 1), date(2026, 6, 30),
                    cache_dir=tmp_path, holdout=False)
    assert requested and all("2026" not in u for u in requested)


def test_holdout_log_appended(tmp_path):
    path = tmp_path / "runs" / "holdout_log.jsonl"
    append_holdout_log({"script": "evaluate_ppo.py", "model": "m.zip",
                        "metrics": {"agent": {"sharpe": 0.5}}}, path=path)
    append_holdout_log({"script": "walkforward.py"}, path=path)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["model"] == "m.zip" and "timestamp" in first


def test_holdout_slice_summary_isolates_holdout():
    from trading_ai_project.backtesting.walkforward import WalkForwardResult, holdout_slice_summary
    idx = pd.date_range("2025-12-30", periods=5, freq="1D", tz="UTC")
    # Dev part doubles, holdout part is flat: holdout return must be 0%.
    equity = pd.Series([10_000, 20_000, 20_000, 20_000, 20_000], index=idx)
    bench = pd.Series([10_000, 10_000, 11_000, 11_000, 11_000], index=idx)
    result = WalkForwardResult(
        folds=[], oos_equity=equity, oos_benchmark_equity=bench,
        oos_summary={}, oos_benchmark_summary={}, initial_balance=10_000)
    m = holdout_slice_summary(result, HOLDOUT_START, 365)
    assert m["strategy"]["total_return_pct"] == pytest.approx(0.0)
    assert m["buy_and_hold"]["total_return_pct"] == pytest.approx(10.0)


def _synthetic_result(dev_returns, holdout_returns):
    """WalkForwardResult with known dev vs holdout bar returns.

    Purely synthetic: no real holdout data is touched (brief C4).
    """
    from trading_ai_project.backtesting.walkforward import WalkForwardResult
    rets = list(dev_returns) + list(holdout_returns)
    end = date(2026, 1, 1) + timedelta(days=len(holdout_returns) - 1)
    idx = pd.date_range(end=end, periods=len(rets) + 1,
                        freq="1D", tz="UTC")
    # Last len(holdout_returns) bars are 2026-01-01 onwards.
    equity = pd.Series(10_000 * np.cumprod([1.0] + [1 + r for r in rets]),
                       index=idx)
    return WalkForwardResult(
        folds=[], oos_equity=equity, oos_benchmark_equity=equity.copy(),
        oos_summary={"total_return_pct": 999.0},
        oos_benchmark_summary={}, initial_balance=10_000)


def test_holdout_slice_returns_excludes_dev():
    from trading_ai_project.backtesting.walkforward import holdout_slice_returns
    result = _synthetic_result([0.10] * 50, [0.01, -0.02, 0.03])
    sliced = holdout_slice_returns(result, HOLDOUT_START)
    assert len(sliced) == 3
    assert sliced.index.min() >= pd.Timestamp(HOLDOUT_START, tz="UTC")
    assert list(sliced.round(6)) == [0.01, -0.02, 0.03]


def test_holdout_log_metrics_separates_mc():
    from trading_ai_project.backtesting.walkforward import holdout_log_metrics, monte_carlo_oos
    # Dev doubles repeatedly, holdout is flat: a dev-contaminated MC
    # would show large gains, the holdout-only MC must not.
    result = _synthetic_result([0.02] * 200, [0.0] * 100)
    mc_full = monte_carlo_oos(result, n_sims=200, block_size=20, seed=1)
    metrics = holdout_log_metrics(result, HOLDOUT_START, 365,
                                  mc_full=mc_full, mc_sims=200,
                                  mc_block_size=20, mc_seed=1)
    assert "monte_carlo_oos" not in metrics  # old ambiguous key gone
    holdout_mc = metrics["monte_carlo_holdout_only"]
    full_mc = metrics["monte_carlo_oos_full_dev_plus_holdout"]
    assert holdout_mc["final_equity_percentiles"][50] == \
        pytest.approx(10_000.0)
    assert holdout_mc["prob_loss"] == 0.0
    assert full_mc["final_equity_percentiles"][50] > 10_000.0
    assert metrics["holdout"]["strategy"]["total_return_pct"] == \
        pytest.approx(0.0)
    assert metrics["oos_full_dev_plus_holdout"] == \
        {"total_return_pct": 999.0}
    # No MC requested: no MC keys at all.
    metrics = holdout_log_metrics(result, HOLDOUT_START, 365)
    assert not any(k.startswith("monte_carlo") for k in metrics)


def test_holdout_log_metrics_short_slice_skips_mc():
    from trading_ai_project.backtesting.walkforward import holdout_log_metrics, monte_carlo_oos
    # Only 10 holdout bars: bootstrap needs >= 2*block returns. The
    # log records the skip instead of crashing after the peek.
    result = _synthetic_result([0.01] * 200, [0.01] * 10)
    mc_full = monte_carlo_oos(result, n_sims=50, block_size=20, seed=1)
    metrics = holdout_log_metrics(result, HOLDOUT_START, 365,
                                  mc_full=mc_full, mc_sims=50,
                                  mc_block_size=20, mc_seed=1)
    skipped = metrics["monte_carlo_holdout_only"]
    assert "skipped" in skipped
    assert skipped["n_holdout_returns"] == 10
