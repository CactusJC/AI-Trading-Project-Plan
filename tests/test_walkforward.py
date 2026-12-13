"""Tests for walk-forward evaluation. Synthetic data only, no network."""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import walk_forward
from trading_ai_project.backtesting.walkforward import format_walk_forward


def make_df(closes):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=len(closes),
                                   freq="1D", tz="UTC"),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": np.ones(len(closes)),
    })


def trending_df(n=900, seed=7):
    rng = np.random.default_rng(seed)
    # Regime shifts so different folds can prefer different parameters.
    drift = np.concatenate([
        np.full(n // 3, 0.002), np.full(n // 3, -0.001),
        np.full(n - 2 * (n // 3), 0.0015)])
    closes = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, n)))
    return make_df(closes)


def test_fold_boundaries_and_coverage():
    df = trending_df(900)
    result = walk_forward(df, train_bars=400, test_bars=100)
    assert len(result.folds) == 5  # test starts 400,500,...,800
    for i, fold in enumerate(result.folds):
        assert fold.test_start == df["timestamp"].iloc[400 + 100 * i]
        assert fold.train_end == df["timestamp"].iloc[399 + 100 * i]
        assert fold.train_start == df["timestamp"].iloc[100 * i]
        assert len(fold.equity) == 100
    # OOS curve covers exactly the test bars, no gaps or overlaps.
    assert len(result.oos_equity) == 500
    assert result.oos_equity.index[0] == df["timestamp"].iloc[400]
    assert result.oos_equity.index[-1] == df["timestamp"].iloc[-1]
    assert result.oos_equity.index.is_monotonic_increasing
    assert not result.oos_equity.index.has_duplicates


def test_no_lookahead_params_ignore_test_data():
    df = trending_df(900)
    baseline = walk_forward(df, train_bars=400, test_bars=100)
    # Mangle everything from the first test bar onward; the first fold's
    # parameters are chosen on bars [0, 400) and must not change.
    mangled = df.copy()
    cols = ["open", "high", "low", "close"]
    mangled.loc[400:, cols] = (mangled.loc[400:, cols].to_numpy()
                               * np.linspace(1, 5, 500)[:, None])
    rerun = walk_forward(mangled, train_bars=400, test_bars=100)
    assert (rerun.folds[0].fast, rerun.folds[0].slow) == \
           (baseline.folds[0].fast, baseline.folds[0].slow)
    assert rerun.folds[0].train_sharpe == pytest.approx(
        baseline.folds[0].train_sharpe)


def test_warmup_trades_not_counted():
    # Steadily rising series: signal is long throughout, so without the
    # warm-up guard a position would open during warm-up. The only entry
    # allowed is at/after the first test bar.
    df = make_df(100 * 1.01 ** np.arange(600))
    result = walk_forward(df, train_bars=300, test_bars=100)
    for fold in result.folds:
        for trade in fold.trades:
            assert trade.entry_time >= fold.test_start
        # Equity starts at the initial balance (flat during warm-up).
        assert fold.equity.iloc[0] <= result.initial_balance * 1.02


def test_oos_chaining_matches_fold_growth():
    df = trending_df(900)
    result = walk_forward(df, train_bars=400, test_bars=100,
                          initial_balance=10_000.0)
    expected = 10_000.0
    for fold in result.folds:
        expected *= fold.equity.iloc[-1] / 10_000.0
    assert result.oos_equity.iloc[-1] == pytest.approx(expected)
    assert result.oos_summary["final_equity"] == pytest.approx(expected)
    expected_bh = 10_000.0
    for fold in result.folds:
        expected_bh *= fold.benchmark_equity.iloc[-1] / 10_000.0
    assert result.oos_benchmark_equity.iloc[-1] == pytest.approx(expected_bh)


def test_deterministic_and_param_stability_reported():
    df = trending_df(900)
    a = walk_forward(df, train_bars=400, test_bars=100)
    b = walk_forward(df, train_bars=400, test_bars=100)
    pd.testing.assert_series_equal(a.oos_equity, b.oos_equity)
    assert [(f.fast, f.slow) for f in a.folds] == \
           [(f.fast, f.slow) for f in b.folds]
    assert a.param_changes == sum(
        1 for x, y in zip(a.folds, a.folds[1:])
        if (x.fast, x.slow) != (y.fast, y.slow))
    text = format_walk_forward(a)
    assert "Out-of-sample total" in text and "distinct pairs" in text


def test_rejects_too_short_series_and_empty_grid():
    with pytest.raises(ValueError):
        walk_forward(trending_df(300), train_bars=400, test_bars=100)
    with pytest.raises(ValueError):
        walk_forward(trending_df(900), train_bars=400, test_bars=100,
                     fast_grid=(50,), slow_grid=(30,))
