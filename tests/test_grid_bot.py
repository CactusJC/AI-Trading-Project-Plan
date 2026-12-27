"""G1 grid bot: fills, no same-bar round trips, restart, accounting."""
import numpy as np
import pandas as pd
import pytest

from grid_bot import (
    GridBot,
    benchmark_window,
    grid_levels,
    run_grid_window,
    summarise,
    window_bounds,
    window_starts,
)


def _bars(close, spread=0.0):
    close = np.asarray(close, dtype=float)
    return close * (1 + spread), close * (1 - spread), close


def test_levels_geometric_range():
    levels = grid_levels(100.0)
    assert len(levels) == 100
    assert levels[0] == pytest.approx(70.0)
    assert levels[-1] == pytest.approx(140.0)
    ratios = np.diff(np.log(levels))
    assert np.allclose(ratios, ratios[0])


def test_exact_touch_does_not_fill():
    bot = GridBot(10_000.0, 100.0)
    buy_level = bot.levels[bot.highest_buy]
    sell_level = bot.levels[bot.lowest_sell]
    bot.step_bar(high=sell_level, low=buy_level, close=100.0)
    assert bot.fills == 0
    assert bot.cycles == 0


def test_trade_through_fills_at_level():
    bot = GridBot(10_000.0, 100.0)
    buy_level = bot.levels[bot.highest_buy]
    bot.step_bar(high=100.0, low=buy_level * 0.999, close=buy_level)
    assert bot.fills == 1


def test_no_same_bar_round_trip():
    bot = GridBot(10_000.0, 100.0)
    buy_level = bot.levels[bot.highest_buy]
    paired_sell = bot.levels[bot.highest_buy + 1]
    # One wide bar trades through both the buy and its paired sell:
    # the buy fills, the paired sell must wait for the next bar.
    bot.step_bar(high=paired_sell * 1.001, low=buy_level * 0.999, close=100.0)
    assert bot.cycles == 0
    bot.step_bar(high=paired_sell * 1.001, low=100.0, close=paired_sell)
    assert bot.cycles == 1
    assert bot.grid_profit > 0


def test_oscillation_inside_range_positive_grid_profit():
    # Repeated 100 -> 90 -> 100 swings, staying inside [70, 140].
    leg = np.linspace(100, 90, 200)
    close = np.concatenate([leg, leg[::-1]] * 6)
    high, low, close = _bars(close, spread=0.001)
    out = run_grid_window(high, low, close, start_price=100.0)
    assert out["cycles"] > 0
    assert out["grid_profit"] > 0
    assert out["outside_range_pct"] == 0.0


def test_straight_decline_leaves_bot_in_btc_no_grid_profit():
    close = np.linspace(100, 60, 500)
    high, low, close = _bars(close)
    out = run_grid_window(high, low, close, start_price=100.0)
    assert out["grid_profit"] == pytest.approx(0.0, abs=1e-9)
    assert out["cycles"] == 0
    assert out["btc_fraction_end"] > 0.99
    assert out["total_return_pct"] < 0
    # Loss is the inventory loss: total PnL is all inventory PnL.
    assert out["inventory_pnl_pct"] == pytest.approx(out["total_return_pct"])


def test_accounting_identity_grid_plus_inventory_is_total():
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 20_000)))
    high, low, close = _bars(close, spread=0.001)
    out = run_grid_window(high, low, close, start_price=100.0)
    assert out["grid_profit"] + out["inventory_pnl"] == pytest.approx(
        out["final_equity"] - 10_000.0)


def test_restart_after_seven_days_outside_range():
    # Fall below the range, then sit there for 8 days of 1m bars.
    decline = np.linspace(100, 60, 200)
    flat = np.full(8 * 24 * 60, 60.0)
    close = np.concatenate([decline, flat])
    high, low, close = _bars(close)
    base = run_grid_window(high, low, close, start_price=100.0)
    restarted = run_grid_window(high, low, close, start_price=100.0,
                                restart=True)
    assert base["restarts"] == 0
    assert restarted["restarts"] == 1
    assert restarted["outside_range_pct"] < base["outside_range_pct"]


def test_benchmarks_flat_price_only_fees():
    daily = np.full(114, 100.0)
    out = benchmark_window(daily, start_price=100.0)
    assert out["cash_return_pct"] == 0.0
    assert out["buy_hold_return_pct"] == pytest.approx(-0.0799, abs=0.001)
    # 50/50 pays the entry fee on half the capital, then no trades.
    assert out["rebalanced_return_pct"] == pytest.approx(-0.0400, abs=0.001)


def test_window_starts_monthly_and_fitting():
    ts = pd.Series(pd.date_range("2020-01-01", "2025-02-06 23:59",
                                 freq="1min", tz="UTC"))
    starts = window_starts(ts)
    dates = [ts.iloc[i].date().isoformat() for i in starts]
    assert dates[0] == "2020-01-01"
    assert dates[-1] == "2024-10-01"  # +114d must end by 2025-02-06
    assert len(dates) == 58


def _window(base_ret, base_sharpe, bench_ret, bench_sharpe):
    variant = {
        "total_return_pct": base_ret, "sharpe": base_sharpe,
        "max_drawdown_pct": -10.0, "grid_profit_pct": 1.0,
        "inventory_pnl_pct": base_ret - 1.0, "grid_apr_pct": 3.0,
        "total_apr_pct": base_ret * 3, "cycles": 10,
        "outside_range_pct": 5.0,
    }
    benchmarks = {
        "buy_hold_return_pct": base_ret - 5, "buy_hold_sharpe": 0.5,
        "buy_hold_max_drawdown_pct": -30.0,
        "rebalanced_return_pct": bench_ret,
        "rebalanced_sharpe": bench_sharpe,
        "rebalanced_max_drawdown_pct": -15.0,
    }
    return {
        "base": variant, "restart": dict(variant),
        "fee_sensitivity": dict(variant),
        "benchmarks": benchmarks,
        "benchmarks_sensitivity": dict(benchmarks),
    }


def test_gate_requires_median_and_win_rate():
    passing = [_window(10, 1.0, 5, 0.5)] * 7 + [_window(0, 0.1, 5, 0.5)] * 3
    assert summarise(passing)["gate"]["grid_edge"] is True
    # Median wins but only half the windows do: no edge.
    mixed = [_window(10, 1.0, 5, 0.5)] * 5 + [_window(0, 0.1, 5, 0.5)] * 5
    gate = summarise(mixed)["gate"]
    assert gate["win_rate_pct"] == 50.0
    assert gate["grid_edge"] is False


def test_window_bounds_by_timestamp_not_row_count():
    # 3 days of 1m bars with a 6-hour gap on day 1: a 2-day window
    # must end at start+2d, not after 2880 rows (which would reach
    # 6 hours into day 3).
    ts = pd.Series(pd.date_range("2021-01-01", periods=3 * 1440,
                                 freq="1min", tz="UTC"))
    ts = ts.drop(ts.index[100:460]).reset_index(drop=True)
    end_idx, daily_ends = window_bounds(ts, 0, window_days=2)
    assert ts.iloc[end_idx - 1] < pd.Timestamp("2021-01-03", tz="UTC")
    assert ts.iloc[end_idx] >= pd.Timestamp("2021-01-03", tz="UTC")
    assert len(daily_ends) == 2
    assert ts.iloc[daily_ends[0]] < pd.Timestamp("2021-01-02", tz="UTC")


def test_sensitivity_win_rate_uses_sensitivity_benchmark():
    window = _window(10, 1.0, 5, 0.5)
    # Sensitivity grid beats the 0.08% benchmark (5) but not its own
    # same-fee benchmark (12): win rate must be 0, not 100.
    window["benchmarks_sensitivity"] = dict(
        window["benchmarks"], rebalanced_return_pct=12.0,
        rebalanced_sharpe=2.0)
    summary = summarise([window])
    assert summary["fee_sensitivity"]["win_vs_rebalanced_pct"] == 0.0
    assert summary["base"]["win_vs_rebalanced_pct"] == 100.0
