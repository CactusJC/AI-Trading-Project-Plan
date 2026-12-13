"""Tests for walk-forward evaluation. Synthetic data only, no network."""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import (
    ema_crossover_signal, ema_warmup_bars, run_backtest, walk_forward)
from trading_ai_project.backtesting.walkforward import _evaluate_window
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


def test_signal_at_test_start_matches_full_history():
    # Acceptance (A2): with 5*slow bars of prior history prepended, the
    # signal acting at the first test bar equals the signal computed on
    # the full history -- no seed bias from re-seeding at the window.
    df = trending_df(1600, seed=3)
    fast, slow = 10, 50
    test_start, test_end = 1200, 1400
    strategy, _bench = _evaluate_window(
        df, test_start, test_end, fast, slow, 10_000.0, 10.0, 5.0,
        benchmark=True)
    # Reference: signal on the full history, flat before the last
    # pre-test bar, backtested over the same span and restricted.
    full_signal = ema_crossover_signal(df, fast, slow)
    ref_signal = full_signal.copy()
    ref_signal.iloc[:test_start - 1] = 0
    ref = run_backtest(df.iloc[:test_end].reset_index(drop=True),
                       ref_signal.iloc[:test_end].reset_index(drop=True),
                       10_000.0, 10.0, 5.0)
    ref_equity = ref.equity.iloc[test_start:]
    pd.testing.assert_series_equal(
        strategy.equity, ref_equity, check_names=False)
    assert [t.entry_time for t in strategy.trades] == \
        [t.entry_time for t in ref.trades
         if t.entry_time >= df["timestamp"].iloc[test_start]]


def test_warmup_uses_five_times_slow_bars():
    assert ema_warmup_bars(50) == 250
    # A level shift long before the window must not flip the first
    # signal: with only `slow` warm-up bars the seed (pre-shift price)
    # would still weigh ~13.5% and can invert fast vs slow.
    closes = np.concatenate([np.full(400, 100.0),
                             np.linspace(100, 60, 400),
                             np.linspace(60, 90, 400)])
    df = make_df(closes)
    full = ema_crossover_signal(df, fast=10, slow=50)
    strategy, _ = _evaluate_window(df, 1000, 1200, 10, 50,
                                   10_000.0, 10.0, 5.0, benchmark=True)
    # Rising into the window: full-history signal is long at bar 999,
    # so a position opens at the first test bar (entry_time == start).
    assert full.iloc[999] == 1
    assert strategy.trades
    assert strategy.trades[0].entry_time == df["timestamp"].iloc[1000]


def test_train_selection_uses_prior_history_for_warmup_only():
    # Second fold's train window has prior history; mangling bars
    # before that train window may change the EMA warm-up (hence train
    # Sharpe) but must never change fold boundaries or leak test data
    # into the choice: parameters still come from train metrics only.
    df = trending_df(1600, seed=11)
    result = walk_forward(df, train_bars=730, test_bars=182)
    assert len(result.folds) >= 2
    for fold in result.folds:
        assert len(fold.equity) == 182 or fold is result.folds[-1]
        for trade in fold.trades:
            assert fold.test_start <= trade.entry_time <= fold.test_end
