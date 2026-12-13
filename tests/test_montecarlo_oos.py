"""Tests for circular bootstrap + OOS Monte Carlo (A3).

Synthetic data only, no network, no torch.
"""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import (
    block_bootstrap,
    format_monte_carlo,
    monte_carlo_oos,
    oos_returns,
    walk_forward,
)


def trending_df(n=900, seed=7):
    rng = np.random.default_rng(seed)
    drift = np.concatenate([
        np.full(n // 3, 0.002), np.full(n // 3, -0.001),
        np.full(n - 2 * (n // 3), 0.0015)])
    closes = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=n, freq="1D",
                                   tz="UTC"),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": np.ones(n),
    })


def test_circular_bootstrap_represents_last_bars():
    # Only the very last return is nonzero (+100%). With block starts
    # restricted to [0, n-block] that bar is almost never sampled
    # (1 of 81 starts); circular starts make it as likely as any bar
    # (20 of 100 starts per block), so the median path must gain.
    returns = np.zeros(100)
    returns[-1] = 1.0
    mc = block_bootstrap(returns, 10_000.0, n_sims=2_000, block_size=20,
                         seed=42)
    assert mc.prob_loss == 0.0
    assert mc.final_equity_percentiles[50] > 10_000.0
    assert mc.final_equity_percentiles[95] >= 40_000.0


def test_circular_bootstrap_deterministic_with_seed():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.001, 0.02, 500)
    a = block_bootstrap(returns, n_sims=500, block_size=20, seed=42)
    b = block_bootstrap(returns, n_sims=500, block_size=20, seed=42)
    c = block_bootstrap(returns, n_sims=500, block_size=20, seed=43)
    assert a.final_equity_percentiles == b.final_equity_percentiles
    assert a.prob_loss == b.prob_loss
    assert a.final_equity_percentiles != c.final_equity_percentiles


def test_oos_mc_uses_only_test_window_returns():
    df = trending_df(1600)
    result = walk_forward(df, train_bars=400, test_bars=100,
                          history_bars=700)
    rets = oos_returns(result)
    # Chained OOS equity covers exactly the test bars (1100..1599);
    # its returns must therefore start after the first test bar and
    # never touch train or history bars.
    assert rets.index[0] == df["timestamp"].iloc[1100]
    assert rets.index[-1] == df["timestamp"].iloc[-1]
    assert len(rets) == len(result.oos_equity)
    # First-bar return is versus the starting balance, not dropped.
    assert rets.iloc[0] == pytest.approx(
        result.oos_equity.iloc[0] / result.initial_balance - 1.0)
    # Mangle all train-period prices: parameters may change, but the
    # OOS return series must still span only test timestamps.
    mangled = df.copy()
    cols = ["open", "high", "low", "close"]
    mangled.loc[:1099, cols] = mangled.loc[:1099, cols].to_numpy() * 3.0
    rerun = walk_forward(mangled, train_bars=400, test_bars=100,
                         history_bars=700)
    assert oos_returns(rerun).index.equals(rets.index)
    mc = monte_carlo_oos(result, n_sims=200, block_size=20, seed=42)
    assert mc.n_sims == 200
    assert 0.0 <= mc.prob_loss <= 1.0
    assert 0.0 <= mc.prob_ruin <= 1.0


def test_monte_carlo_labels_name_the_return_source():
    rng = np.random.default_rng(3)
    mc = block_bootstrap(rng.normal(0.0, 0.02, 300), n_sims=100, seed=42)
    assert "in-sample" in format_monte_carlo(
        mc, 10_000.0, label="in-sample")
    assert "out-of-sample" in format_monte_carlo(
        mc, 10_000.0, label="out-of-sample")
    assert "circular block bootstrap" in format_monte_carlo(mc, 10_000.0)
