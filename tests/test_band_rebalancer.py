"""Offline synthetic tests for H1 band rebalancer."""
import numpy as np
import pandas as pd

from band_rebalancer import (
    BRAKE_TARGET,
    EVAL_VARIANTS,
    TARGET,
    brake_targets,
    gate,
    run_evaluation,
    run_portfolio,
)


def _run(prices, targets=None, band=0.025):
    prices = np.asarray(prices, dtype=float)
    if targets is None:
        targets = np.full(len(prices), TARGET)
    return run_portfolio(prices, prices, targets, band=band)


def test_oscillation_beats_never_rebalanced():
    # Price oscillates and ends where it started: rebalancing sells
    # high / buys low, never-rebalanced ends flat (minus entry fee).
    prices = [100.0]
    for _ in range(20):
        prices += [120.0, 120.0, 100.0, 100.0]  # fills lag one bar
    band = _run(prices)
    never = _run(prices, band=np.inf)
    assert band["final_equity"] > never["final_equity"]
    assert band["trades"] > never["trades"]


def test_straight_rise_lags_buy_and_hold():
    prices = 100.0 * 1.01 ** np.arange(200)
    band = _run(prices)
    bh = _run(prices, targets=np.ones(len(prices)), band=np.inf)
    assert band["final_equity"] < bh["final_equity"]


def test_weight_at_decision_within_band_or_trade_pending():
    # After a rebalance fill at the open, weight is back at target
    # (within fee drag); it can only drift past target+band between
    # a close decision and the next open fill.
    rng = np.random.default_rng(7)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 500)))
    run = _run(prices)
    assert run["avg_btc_weight_pct"] < (TARGET + 0.10) * 100
    assert run["end_btc_weight_pct"] <= 100.0


def test_brake_switches_one_bar_after_daily_close_cross():
    # 250 daily bars flat at 100, then a drop below SMA on day 250.
    daily_close = np.concatenate([np.full(250, 100.0), [50.0, 50.0]])
    daily = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=len(daily_close),
                                   freq="D", tz="UTC"),
        "close": daily_close,
    })
    # Hourly bars on the drop day (day index 250) and the next day.
    drop_day = daily["timestamp"].iloc[250]
    hourly = pd.Series(pd.date_range(drop_day, periods=48, freq="h",
                                     tz="UTC"))
    targets = brake_targets(hourly, daily)
    # During the drop day the daily close is not yet known: still 50%.
    assert (targets[:23] == TARGET).all()
    # At the 23:00 bar close the daily close is known: brake target,
    # so the trade fills at the next open (first bar of next day).
    assert targets[23] == BRAKE_TARGET
    assert (targets[24:] == BRAKE_TARGET).all()


def test_accounting_fees_and_turnover():
    prices = [100.0, 120.0, 100.0, 120.0, 100.0]
    run = _run(prices)
    assert run["fees_paid"] > 0
    assert run["turnover_x_capital"] > TARGET  # initial buy plus rebalances
    cash = _run(prices, targets=np.zeros(len(prices)), band=np.inf)
    assert cash["final_equity"] == 10_000.0
    assert cash["fees_paid"] == 0.0


def test_gate_logic():
    def row(ret, sharpe, dd):
        return {"total_return_pct": ret, "sharpe": sharpe,
                "max_drawdown_pct": dd}
    chained = {
        "buy_hold": row(100, 1.0, -70),
        "A_band_2.5pp": row(50, 1.1, -35),
        "B_brake": row(45, 1.2, -25),
    }
    w114 = [{"A_band_2.5pp": row(-20, 0, -20), "B_brake": row(-15, 0, -15)}]
    w365 = [{"A_band_2.5pp": row(10, 1.0, -30),
             "B_brake": row(9, 1.1, -20)}] * 3
    g = gate(chained, w114, w365)
    assert g["A_band_2.5pp"]["passes"]
    assert g["B_brake"]["passes"]
    assert g["B_vs_A"]["kept"]


def test_evaluation_is_variant_b_plus_benchmarks_only():
    # H2/H3: B unchanged + benchmarks, no A / sensitivity rows.
    n = 24 * 200
    ts = pd.date_range("2025-02-07", periods=n, freq="1h", tz="UTC")
    price = 100.0 * (1.0 + 0.1 * np.sin(np.arange(n) / 50.0))
    df = pd.DataFrame({"timestamp": ts, "open": price, "close": price})
    days = pd.date_range("2024-01-01", periods=450, freq="1D", tz="UTC")
    daily = pd.DataFrame({"timestamp": days, "close": np.full(450, 100.0)})
    out = run_evaluation(df, daily)
    assert tuple(out["chained"]) == EVAL_VARIANTS
    assert out["bars"] == n
    assert out["windows_114"]  # 200d slice fits 114d windows
    assert tuple(k for k in out["windows_114"][0] if k != "start") \
        == EVAL_VARIANTS
    assert out["chained"]["cash"]["total_return_pct"] == 0.0
