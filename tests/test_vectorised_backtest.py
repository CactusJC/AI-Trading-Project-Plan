"""B5/B6 tests: shared PERIODS_PER_YEAR and vectorised run_backtest.

The reference below is the original per-bar implementation, kept here
verbatim in logic so the vectorised engine must prove bar-for-bar
identical equity and trades on synthetic data (brief B6 acceptance).
"""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import PERIODS_PER_YEAR, run_backtest
from trading_ai_project.backtesting.constants import (
    PERIODS_PER_YEAR as CONSTANTS_PPY,
)
from trading_ai_project.rl import common as rl_common


def reference_run_backtest(df, signal, initial_balance=10_000.0,
                           fee_bps=10.0, slippage_bps=5.0):
    """Original loop implementation (pre-B6), returns (equity, trades)."""
    fee_rate, slip_rate = fee_bps / 10_000, slippage_bps / 10_000
    cash, qty = initial_balance, 0.0
    trades = []
    open_trade = None
    equity = np.empty(len(df))
    for t in range(len(df)):
        if t > 0:
            want_long = int(signal.iloc[t - 1]) == 1
            open_price = float(df["open"].iloc[t])
            if want_long and qty == 0 and cash > 0:
                fill = open_price * (1 + slip_rate)
                qty = cash / (fill * (1 + fee_rate))
                fee = qty * fill * fee_rate
                cash = 0.0
                open_trade = [df["timestamp"].iloc[t], fill, None, None,
                              qty, fee]
                trades.append(open_trade)
            elif not want_long and qty > 0:
                fill = open_price * (1 - slip_rate)
                fee = qty * fill * fee_rate
                cash = qty * fill - fee
                if open_trade is not None:
                    open_trade[2] = df["timestamp"].iloc[t]
                    open_trade[3] = fill
                    open_trade[5] += fee
                    open_trade = None
                qty = 0.0
        equity[t] = cash + qty * float(df["close"].iloc[t])
    if open_trade is not None and qty > 0:
        fill = float(df["close"].iloc[-1]) * (1 - slip_rate)
        fee = qty * fill * fee_rate
        open_trade[2] = df["timestamp"].iloc[-1]
        open_trade[3] = fill
        open_trade[5] += fee
        equity[-1] = qty * fill - fee
    return equity, trades


def make_df(n, seed=0, freq="15min"):
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    opens = closes * np.exp(rng.normal(0, 0.002, n))
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq=freq,
                                   tz="UTC"),
        "open": opens, "high": np.maximum(opens, closes),
        "low": np.minimum(opens, closes), "close": closes,
        "volume": np.ones(n),
    })


def assert_identical(df, signal, **kwargs):
    result = run_backtest(df, signal, **kwargs)
    ref_equity, ref_trades = reference_run_backtest(df, signal, **kwargs)
    np.testing.assert_array_equal(result.equity.to_numpy(), ref_equity)
    assert len(result.trades) == len(ref_trades)
    for trade, ref in zip(result.trades, ref_trades):
        assert trade.entry_time == ref[0]
        assert trade.entry_price == ref[1]
        assert trade.exit_time == ref[2]
        assert trade.exit_price == ref[3]
        assert trade.quantity == ref[4]
        assert trade.fees_paid == ref[5]
    return result


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fee_bps,slippage_bps", [(10.0, 5.0), (0.0, 0.0),
                                                  (25.0, 10.0)])
def test_vectorised_identical_random_signals(seed, fee_bps, slippage_bps):
    df = make_df(2_000, seed=seed)
    rng = np.random.default_rng(seed + 100)
    # Sticky signal: realistic holding periods, many transitions.
    signal = pd.Series((np.cumsum(rng.normal(0, 1, len(df))) > 0).astype(int))
    assert_identical(df, signal, fee_bps=fee_bps, slippage_bps=slippage_bps)


def test_vectorised_identical_edge_cases():
    df = make_df(50, seed=3)
    # Never long, always long (open at end), long only on last signal
    # (entry on final bar + final-close exit), alternating every bar.
    assert_identical(df, pd.Series(np.zeros(50, dtype=int)))
    assert_identical(df, pd.Series(np.ones(50, dtype=int)))
    last = np.zeros(50, dtype=int)
    last[-2] = 1
    assert_identical(df, pd.Series(last))
    assert_identical(df, pd.Series(np.arange(50) % 2))
    assert_identical(df.iloc[:1].reset_index(drop=True),
                     pd.Series([1]))
    assert_identical(df.iloc[:2].reset_index(drop=True),
                     pd.Series([1, 1]))


def test_vectorised_identical_large_intraday():
    # 15m-scale bar count; correctness only (timing is not asserted).
    df = make_df(50_000, seed=5)
    rng = np.random.default_rng(6)
    signal = pd.Series((np.cumsum(rng.normal(0, 1, len(df))) > 0).astype(int))
    assert_identical(df, signal)


def test_shared_periods_per_year_single_definition():
    # Backtest package, constants module and RL side are the same object.
    assert PERIODS_PER_YEAR is CONSTANTS_PPY
    assert rl_common.PERIODS_PER_YEAR is CONSTANTS_PPY
    for interval in ("1m", "5m", "15m", "30m", "1h", "4h", "1d"):
        assert interval in PERIODS_PER_YEAR
    assert PERIODS_PER_YEAR["15m"] == 365 * 24 * 4
    assert PERIODS_PER_YEAR["5m"] == 365 * 24 * 12
    assert PERIODS_PER_YEAR["1d"] == 365
