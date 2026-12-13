"""Tests for brief A7 smaller methodology items. Offline/synthetic only."""
import hashlib
import io
import zipfile
from datetime import date
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import data as data_mod
from trading_ai_project.backtesting import validate_ohlcv, walk_forward
from trading_ai_project.backtesting.walkforward import format_walk_forward


def make_df(n=600, freq="1D", start="2020-01-01", growth=1.01):
    closes = 100 * growth ** np.arange(n)
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=n, freq=freq, tz="UTC"),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": np.ones(n),
    })


# --- fold-end position handling -------------------------------------------

def test_fold_end_position_closed_with_exit_costs_not_carried():
    # Steadily rising: signal long in every fold, so each fold ends with
    # an open position. It must be closed at the fold's last close
    # (exit_time == test_end) paying fee+slippage, and the next fold
    # starts flat (its own entry, its own costs).
    df = make_df(1600)
    costly = walk_forward(df, train_bars=400, test_bars=100,
                          fee_bps=10.0, slippage_bps=5.0, history_bars=700)
    free = walk_forward(df, train_bars=400, test_bars=100,
                        fee_bps=0.0, slippage_bps=0.0, history_bars=700)
    for fold, free_fold in zip(costly.folds, free.folds):
        assert fold.trades, "rising series should trade every fold"
        last = fold.trades[-1]
        assert last.exit_time == fold.test_end
        assert last.exit_price is not None
        # Exit cost is in the fold equity: strictly below the no-cost run.
        assert fold.equity.iloc[-1] < free_fold.equity.iloc[-1]
        # Benchmark pays the same fold-end exit.
        assert fold.benchmark_equity.iloc[-1] < \
            free_fold.benchmark_equity.iloc[-1]
    text = format_walk_forward(costly)
    assert "fold ends" in text and "no position" in text


def test_configurations_tried_reported():
    df = make_df(1600, growth=1.002)
    result = walk_forward(df, train_bars=400, test_bars=100,
                          history_bars=700)
    # Default grid fast 5/10/20/30 x slow 30/50/100/200, fast<slow: 15.
    assert result.configurations_tried == 15
    assert result.configuration_evaluations == 15 * len(result.folds)
    text = format_walk_forward(result)
    assert "15 parameter configurations in the grid" in text


# --- missing bars / gaps ----------------------------------------------------

def test_intraday_missing_bars_over_threshold_fails():
    df = make_df(2000, freq="15min", growth=1.0001)
    gapped = df.drop(index=range(500, 510)).reset_index(drop=True)  # 10 bars
    with pytest.raises(ValueError, match="too many missing 15m bars"):
        validate_ohlcv(gapped, "15m")


def test_intraday_small_gap_reported_with_largest_gaps():
    df = make_df(2000, freq="15min", growth=1.0001)
    gapped = df.drop(index=[500]).reset_index(drop=True)  # 1 of 2000 = 0.05%
    _clean, quality = validate_ohlcv(gapped, "15m")
    assert quality.missing_bars == 1
    assert quality.expected_bars == 2000
    assert quality.missing_fraction == pytest.approx(0.0005)
    assert len(quality.largest_gaps) == 1
    gap_start, gap_end, n = quality.largest_gaps[0]
    assert n == 1 and gap_start == gap_end == df["timestamp"].iloc[500]


def test_daily_missing_bars_warns_but_does_not_fail():
    df = make_df(100)
    gapped = df.drop(index=range(10, 20)).reset_index(drop=True)  # 10%
    with pytest.warns(UserWarning, match="daily data has gaps"):
        _clean, quality = validate_ohlcv(gapped, "1d")
    assert quality.missing_bars == 10
    assert quality.largest_gaps[0][2] == 10


def test_complete_data_reports_zero_missing():
    _clean, quality = validate_ohlcv(make_df(50, freq="1h"), "1h")
    assert quality.missing_bars == 0 and quality.missing_pct == 0.0
    assert quality.largest_gaps == ()


# --- checksum + retry --------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(code):
    return HTTPError("https://example.invalid/x", code, "err", None, None)


def test_fetch_retries_transient_errors_with_backoff():
    attempts = []
    sleeps = []

    def opener(url, timeout=None):
        attempts.append(url)
        if len(attempts) < 3:
            raise http_error(503)
        return FakeResponse(b"payload")

    out = data_mod._fetch_bytes("https://example.invalid/x", retries=3,
                                backoff=0.5, opener=opener,
                                sleep=sleeps.append)
    assert out == b"payload"
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]  # exponential backoff


def test_fetch_does_not_retry_404():
    attempts = []

    def opener(url, timeout=None):
        attempts.append(url)
        raise http_error(404)

    with pytest.raises(HTTPError):
        data_mod._fetch_bytes("https://example.invalid/x", opener=opener,
                              sleep=lambda s: None)
    assert len(attempts) == 1


def test_fetch_retries_connection_errors_then_gives_up():
    attempts = []

    def opener(url, timeout=None):
        attempts.append(url)
        raise URLError("down")

    with pytest.raises(URLError):
        data_mod._fetch_bytes("https://example.invalid/x", retries=2,
                              opener=opener, sleep=lambda s: None)
    assert len(attempts) == 3


def _zip_bytes():
    buf = io.BytesIO()
    rows = []
    for day in (1, 2, 3):
        ts = int(pd.Timestamp(f"2024-01-0{day}", tz="UTC").timestamp() * 1000)
        rows.append(f"{ts},100,110,90,105,1,{ts},0,0,0,0,0")
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BTCUSDT-1d-2024-01.csv", "\n".join(rows) + "\n")
    return buf.getvalue()


def test_download_verifies_checksum_and_caches_sidecar(tmp_path, monkeypatch):
    payload = _zip_bytes()
    digest = hashlib.sha256(payload).hexdigest()

    def fake_fetch(url, **kwargs):
        if url.endswith(".CHECKSUM"):
            return f"{digest}  BTCUSDT-1d-2024-01.zip\n".encode()
        return payload

    monkeypatch.setattr(data_mod, "_fetch_bytes", fake_fetch)
    _df, quality = data_mod.download_klines(
        "BTCUSDT", "1d", date(2024, 1, 1), date(2024, 1, 3),
        cache_dir=tmp_path)
    assert quality.rows == 3
    assert (tmp_path / "BTCUSDT-1d-2024-01.zip.CHECKSUM").exists()
    # Second load is offline: corrupt the cache and the sidecar check
    # must refuse it without any fetch.
    (tmp_path / "BTCUSDT-1d-2024-01.zip").write_bytes(b"corrupt")
    monkeypatch.setattr(data_mod, "_fetch_bytes",
                        lambda url, **kw: (_ for _ in ()).throw(
                            AssertionError("must not fetch")))
    with pytest.raises(ValueError, match="checksum mismatch"):
        data_mod.download_klines("BTCUSDT", "1d", date(2024, 1, 1),
                                 date(2024, 1, 3), cache_dir=tmp_path)


def test_download_checksum_mismatch_aborts_before_caching(tmp_path, monkeypatch):
    payload = _zip_bytes()

    def fake_fetch(url, **kwargs):
        if url.endswith(".CHECKSUM"):
            return b"0" * 64 + b"  BTCUSDT-1d-2024-01.zip\n"
        return payload

    monkeypatch.setattr(data_mod, "_fetch_bytes", fake_fetch)
    with pytest.raises(ValueError, match="checksum mismatch"):
        data_mod.download_klines("BTCUSDT", "1d", date(2024, 1, 1),
                                 date(2024, 1, 3), cache_dir=tmp_path)
    assert not (tmp_path / "BTCUSDT-1d-2024-01.zip").exists()


def test_download_without_checksum_warns_and_proceeds(tmp_path, monkeypatch, capsys):
    payload = _zip_bytes()

    def fake_fetch(url, **kwargs):
        if url.endswith(".CHECKSUM"):
            raise http_error(404)
        return payload

    monkeypatch.setattr(data_mod, "_fetch_bytes", fake_fetch)
    _df, quality = data_mod.download_klines(
        "BTCUSDT", "1d", date(2024, 1, 1), date(2024, 1, 3),
        cache_dir=tmp_path)
    assert quality.rows == 3
    assert "no checksum available" in capsys.readouterr().out


def test_gap_report_lists_accepted_gap_locations():
    df = make_df(2000, freq="15min", growth=1.0001)
    gapped = df.drop(index=[500, 900]).reset_index(drop=True)
    _clean, quality = validate_ohlcv(gapped, "15m")
    report = quality.gap_report()
    assert "largest gaps:" in report and "(1 bars)" in report
    assert str(df["timestamp"].iloc[500]) in report
    _clean, complete = validate_ohlcv(df, "15m")
    assert complete.gap_report() == ""
