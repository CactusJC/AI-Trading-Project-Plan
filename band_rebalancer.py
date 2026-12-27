"""H1: band-rebalancer backtest (brief H, AGENTS.md).

A constant-weight BTC/stablecoin portfolio rebalanced on bands is a
grid without a range: every rebalance is a "grid line hit", it works
at any price, and exposure never exceeds the target weight. G1 showed
a stop/restart on a grid hurts (40% vs 47% windows won); the only
addition tested here is one fixed trend brake.

Setup (pre-declared in AGENTS.md): 1h Binance BTCUSDT, dev
train+validation only (2020-01-01..2025-02-06; the 2025 test slice
and 2026 holdout are never loaded). Daily bars from 2017-08 are SMA
warm-up only and never count in any metric. Weights are checked at
each 1h close, trades fill at the next open, spot, maker fee 0.08%,
no slippage. Variant A: target 50% BTC, rebalance back to target when
the weight deviates more than 2.5 percentage points. Variant B: as A
but target 20% while the daily close is below the daily SMA 200
(computed at the daily close, effective from the next bar; a target
switch rebalances at the next open). Sensitivity rows (reported,
never used to pick): band 5pp; costs 0.10% taker + 0.05% slippage.
Benchmarks at the same costs: buy-and-hold, cash, 50/50 rebalanced
daily, 50/50 bought once and never rebalanced, and the G1 base grid
(reused per 114-day window from results/grid-bot-2026-12).

Evaluation: one chained run, the same 58 monthly-start 114-day
windows as G1, and overlapping 365-day windows with monthly starts.
Gate (pre-registered) per variant: chained max drawdown <= 60% of
buy-and-hold's, chained Sharpe >= buy-and-hold's, worst 114-day
window better than the G1 grid's worst (-46.34%). B is only kept if
it also beats A on Sharpe and max drawdown in the chained run and in
a majority of the 365-day windows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from trading_ai_project.backtesting.data import append_holdout_log, last_complete_month_end
from trading_ai_project.rl.common import load_data

CAPITAL = 10_000.0
MAKER_FEE = 0.0008
SENSITIVITY_COST = 0.0010 + 0.0005  # taker + slippage
TARGET = 0.50
BRAKE_TARGET = 0.20
BAND = 0.025
SENSITIVITY_BAND = 0.05
SMA_DAYS = 200
DEV_TRAIN_VAL_END = "2025-02-06"
TEST_SLICE_START = "2025-02-07"  # day after train+validation ends
TEST_SLICE_END = "2025-12-31"
HOLDOUT_START = "2026-01-01"
# H2/H3 (owner decision 2026-12-27): variant B only, unchanged,
# plus the H1 benchmarks. No A, no sensitivity rows.
EVAL_VARIANTS = ("B_brake", "buy_hold", "cash", "daily_50_50",
                 "never_50_50")
GRID_WORST_114_PCT = -46.34


def brake_targets(timestamps: pd.Series, daily: pd.DataFrame) -> np.ndarray:
    """Target weight decided at each 1h bar close (variant B).

    The daily close for day d is known at the close of the 23:00 bar
    on d, so that bar's decision may use it; earlier bars use the
    last completed day. No bar uses a daily close from its future.
    """
    daily = daily.sort_values("timestamp").reset_index(drop=True)
    sma = daily["close"].rolling(SMA_DAYS).mean()
    below = (daily["close"] < sma).to_numpy()
    # Daily bar for day d completes at d+1 00:00; it is usable for a
    # decision at bar close >= that moment, i.e. bar start >= d 23:00.
    usable_from = (pd.DatetimeIndex(daily["timestamp"])
                   + pd.Timedelta(hours=23))
    ts = pd.DatetimeIndex(timestamps)
    idx = usable_from.searchsorted(ts, side="right") - 1
    targets = np.full(len(ts), TARGET)
    known = idx >= 0
    targets[known & below[np.maximum(idx, 0)]] = BRAKE_TARGET
    return targets


def run_portfolio(open_: np.ndarray, close: np.ndarray,
                  targets: np.ndarray, band: float = BAND,
                  cost: float = MAKER_FEE, capital: float = CAPITAL,
                  daily_rebalance: bool = False,
                  is_day_end: np.ndarray | None = None) -> dict:
    """Simulate a target-weight portfolio on 1h bars.

    Initial position is established at the first open (fee on the BTC
    bought). Decisions at each close trade at the next open. Final
    equity is marked at the last close, no liquidation fee (as G1).
    """
    n = len(close)
    if is_day_end is None:
        is_day_end = np.zeros(n, dtype=bool)
        is_day_end[23::24] = True
    target = float(targets[0])
    btc = capital * target / (open_[0] * (1.0 + cost)) if target else 0.0
    cash = capital * (1.0 - target)
    trades = 1 if target else 0
    turnover = capital * target
    fees = capital * target * cost / (1.0 + cost)
    pending: float | None = None
    daily_equity = [cash + btc * open_[0]]
    weights = np.empty(n)
    target_used = np.empty(n)
    for t in range(n):
        if pending is not None:
            price = open_[t]
            equity = cash + btc * price
            want_btc_value = pending * equity
            delta = want_btc_value - btc * price  # + buy, - sell
            if abs(delta) > 1e-9:
                fee = abs(delta) * cost
                if delta > 0:  # buy: fee taken from cash spent
                    spend = min(delta + fee, cash)
                    qty = spend / (price * (1.0 + cost))
                    fees += spend - qty * price
                    cash -= spend
                    btc += qty
                    turnover += spend
                else:  # sell: fee taken from proceeds
                    qty = min(-delta / price, btc)
                    proceeds = qty * price * (1.0 - cost)
                    fees += qty * price * cost
                    btc -= qty
                    cash += proceeds
                    turnover += qty * price
                trades += 1
            target = pending
            pending = None
        equity_close = cash + btc * close[t]
        weights[t] = btc * close[t] / equity_close if equity_close else 0.0
        target_used[t] = target
        if is_day_end[t]:
            daily_equity.append(equity_close)
        # Decision at this close, fills at next open.
        new_target = float(targets[t])
        if t + 1 < n and (abs(weights[t] - new_target) > band
                          or new_target != target
                          or (daily_rebalance and is_day_end[t])):
            pending = new_target
    final = cash + btc * close[-1]
    if daily_equity[-1] != final:
        daily_equity.append(final)
    return {
        "final_equity": float(final),
        "total_return_pct": float(final / capital - 1.0) * 100,
        "daily_equity": daily_equity,
        "trades": trades,
        "turnover_x_capital": float(turnover / capital),
        "fees_paid": float(fees),
        "avg_btc_weight_pct": float(weights.mean() * 100),
        "pct_time_brake_target": float(
            np.mean(target_used == BRAKE_TARGET) * 100),
        "end_btc_weight_pct": float(weights[-1] * 100),
    }


def metrics(run: dict, days: float, capital: float = CAPITAL) -> dict:
    equity = np.asarray(run["daily_equity"], dtype=float)
    returns = np.diff(equity) / equity[:-1]
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / std * math.sqrt(365)) if std > 0 else 0.0
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min(equity / peak - 1.0)) * 100
    # Longest consecutive days below the running peak.
    underwater = equity < peak
    longest = current = 0
    for u in underwater:
        current = current + 1 if u else 0
        longest = max(longest, current)
    out = {k: v for k, v in run.items() if k != "daily_equity"}
    out.update({
        "cagr_pct": float((run["final_equity"] / capital)
                          ** (365.0 / days) - 1.0) * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd,
        "longest_underwater_days": int(longest),
    })
    return out


def variants(targets_b: np.ndarray, n: int) -> dict[str, dict]:
    """Name -> run_portfolio kwargs (targets sliced by caller)."""
    flat = np.full(n, TARGET)
    return {
        "A_band_2.5pp": {"targets": flat, "band": BAND},
        "B_brake": {"targets": targets_b, "band": BAND},
        "A_band_5pp_sens": {"targets": flat, "band": SENSITIVITY_BAND},
        "A_cost_sens": {"targets": flat, "band": BAND,
                        "cost": SENSITIVITY_COST},
        "buy_hold": {"targets": np.ones(n), "band": np.inf},
        "cash": {"targets": np.zeros(n), "band": np.inf},
        "daily_50_50": {"targets": flat, "band": np.inf,
                        "daily_rebalance": True},
        "never_50_50": {"targets": flat, "band": np.inf},
    }


def run_slice(df: pd.DataFrame, targets_b: np.ndarray,
              start: int, end: int, days: float,
              names: tuple[str, ...] | None = None) -> dict:
    sub = df.iloc[start:end]
    is_day_end = (sub["timestamp"].dt.hour == 23).to_numpy()
    # A window starting mid-day still samples its last bar as a day end
    # only via the final-equity append in run_portfolio.
    out = {}
    all_variants = variants(targets_b[start:end], end - start)
    for name in names or tuple(all_variants):
        kw = all_variants[name]
        run = run_portfolio(sub["open"].to_numpy(), sub["close"].to_numpy(),
                            is_day_end=is_day_end, **kw)
        out[name] = metrics(run, days)
    return out


def window_starts(timestamps: pd.Series, window_days: int) -> list[int]:
    ts = pd.DatetimeIndex(timestamps)
    starts = []
    month_starts = pd.date_range(ts[0].normalize().replace(day=1),
                                 ts[-1], freq="MS", tz="UTC")
    data_end = ts[-1] + pd.Timedelta(hours=1)
    for start in month_starts:
        if start < ts[0] or start + pd.Timedelta(days=window_days) > data_end:
            continue
        idx = int(ts.searchsorted(start))
        if idx < len(ts) and ts[idx] == start:
            starts.append(idx)
    return starts


def run_windows(df: pd.DataFrame, targets_b: np.ndarray,
                window_days: int,
                names: tuple[str, ...] | None = None) -> list[dict]:
    ts = pd.DatetimeIndex(df["timestamp"])
    rows = []
    for s in window_starts(df["timestamp"], window_days):
        end = int(ts.searchsorted(ts[s] + pd.Timedelta(days=window_days)))
        row = {"start": str(ts[s].date()),
               **run_slice(df, targets_b, s, end, float(window_days),
                           names=names)}
        rows.append(row)
    return rows


def summarise_windows(rows: list[dict]) -> dict:
    names = [k for k in rows[0] if k != "start"]
    summary = {}
    for name in names:
        rets = np.array([r[name]["total_return_pct"] for r in rows])
        sharpes = np.array([r[name]["sharpe"] for r in rows])
        dds = np.array([r[name]["max_drawdown_pct"] for r in rows])
        summary[name] = {
            "median_return_pct": float(np.median(rets)),
            "q1_return_pct": float(np.percentile(rets, 25)),
            "q3_return_pct": float(np.percentile(rets, 75)),
            "worst_return_pct": float(rets.min()),
            "median_sharpe": float(np.median(sharpes)),
            "median_max_drawdown_pct": float(np.median(dds)),
            "median_trades": float(np.median(
                [r[name]["trades"] for r in rows])),
        }
    return summary


def gate(chained: dict, windows_114: list[dict],
         windows_365: list[dict]) -> dict:
    bh = chained["buy_hold"]
    out = {}
    for variant in ("A_band_2.5pp", "B_brake"):
        v = chained[variant]
        worst_114 = min(r[variant]["total_return_pct"] for r in windows_114)
        checks = {
            "max_dd_le_60pct_buy_hold": bool(
                abs(v["max_drawdown_pct"])
                <= 0.60 * abs(bh["max_drawdown_pct"])),
            "sharpe_ge_buy_hold": bool(v["sharpe"] >= bh["sharpe"]),
            "worst_114_better_than_grid": bool(
                worst_114 > GRID_WORST_114_PCT),
            "worst_114_pct": float(worst_114),
        }
        checks["passes"] = bool(all(
            checks[k] for k in ("max_dd_le_60pct_buy_hold",
                                "sharpe_ge_buy_hold",
                                "worst_114_better_than_grid")))
        out[variant] = checks
    a, b = chained["A_band_2.5pp"], chained["B_brake"]
    sharpe_wins = np.mean([r["B_brake"]["sharpe"]
                           > r["A_band_2.5pp"]["sharpe"]
                           for r in windows_365]) * 100
    dd_wins = np.mean([r["B_brake"]["max_drawdown_pct"]
                       > r["A_band_2.5pp"]["max_drawdown_pct"]
                       for r in windows_365]) * 100
    out["B_vs_A"] = {
        "chained_sharpe_beats_A": bool(b["sharpe"] > a["sharpe"]),
        "chained_max_dd_beats_A": bool(
            b["max_drawdown_pct"] > a["max_drawdown_pct"]),
        "windows_365_sharpe_win_pct": float(sharpe_wins),
        "windows_365_max_dd_win_pct": float(dd_wins),
        "kept": bool(b["sharpe"] > a["sharpe"]
                     and b["max_drawdown_pct"] > a["max_drawdown_pct"]
                     and sharpe_wins > 50 and dd_wins > 50),
    }
    return out


def run_study(df: pd.DataFrame, daily: pd.DataFrame) -> dict:
    targets_b = brake_targets(df["timestamp"], daily)
    days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days + 1
    chained = run_slice(df, targets_b, 0, len(df), float(days))
    windows_114 = run_windows(df, targets_b, 114)
    windows_365 = run_windows(df, targets_b, 365)
    return {
        "chained": chained,
        "chained_days": int(days),
        "windows_114": windows_114,
        "windows_114_summary": summarise_windows(windows_114),
        "windows_365": windows_365,
        "windows_365_summary": summarise_windows(windows_365),
        "gate": gate(chained, windows_114, windows_365),
    }


def run_evaluation(df: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """H2/H3: variant B unchanged + benchmarks on one slice, once.

    Chained run over the whole slice plus monthly-start 114-day
    windows inside it (365-day windows do not fit a <1y slice).
    Daily bars are SMA warm-up / brake input only, causal via
    brake_targets; they never count in any metric.
    """
    targets_b = brake_targets(df["timestamp"], daily)
    days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days + 1
    chained = run_slice(df, targets_b, 0, len(df), float(days),
                        names=EVAL_VARIANTS)
    windows_114 = run_windows(df, targets_b, 114, names=EVAL_VARIANTS)
    return {
        "slice_start": str(df["timestamp"].iloc[0]),
        "slice_end": str(df["timestamp"].iloc[-1]),
        "bars": int(len(df)),
        "chained_days": int(days),
        "chained": chained,
        "windows_114": windows_114,
        "windows_114_summary": (summarise_windows(windows_114)
                                if windows_114 else {}),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=DEV_TRAIN_VAL_END,
                    help="train+validation end; later dates are refused")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--test-slice", action="store_true",
                    help="H2: variant B once on the 2025 test slice "
                         f"({TEST_SLICE_START}..{TEST_SLICE_END})")
    ap.add_argument("--holdout", action="store_true",
                    help="H3: variant B once on the 2026 holdout "
                         "(logged in runs/holdout_log.jsonl)")
    args = ap.parse_args(argv)
    if args.test_slice and args.holdout:
        raise SystemExit("--test-slice and --holdout are separate "
                         "one-time runs; pick one")
    if args.test_slice or args.holdout:
        if args.holdout:
            start, end = HOLDOUT_START, str(last_complete_month_end())
        else:
            start, end = TEST_SLICE_START, TEST_SLICE_END
        df = load_data(args.symbol, "1h", start, end=end,
                       cache_dir=args.cache_dir, holdout=args.holdout)
        daily = load_data(args.symbol, "1d", "2017-08-01", end=end,
                          cache_dir=args.cache_dir,
                          holdout=args.holdout)
        label = "H3 holdout" if args.holdout else "H2 test slice"
        print(f"{label}: {len(df)} bars "
              f"({df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}); "
              f"daily SMA input {len(daily)} bars")
        result = {"mode": "holdout" if args.holdout else "test_slice",
                  **run_evaluation(df, daily)}
        for name, v in result["chained"].items():
            print(f"{name:<18} return {v['total_return_pct']:+8.2f}% "
                  f"CAGR {v['cagr_pct']:+6.2f}% Sharpe {v['sharpe']:.2f} "
                  f"maxDD {v['max_drawdown_pct']:.2f}% trades {v['trades']} "
                  f"fees {v['fees_paid']:.0f} "
                  f"avgW {v['avg_btc_weight_pct']:.1f}% "
                  f"brake {v['pct_time_brake_target']:.1f}%")
        print(f"114d windows: {len(result['windows_114'])}")
        if args.holdout:
            append_holdout_log({
                "script": "band_rebalancer.py --holdout",
                "args": vars(args),
                "variant": "B_brake",
                "slice": [result["slice_start"], result["slice_end"]],
                "metrics": result["chained"],
            })
            print("logged in runs/holdout_log.jsonl")
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(result, indent=2))
            print(f"wrote {args.json_out}")
        return
    if args.end > DEV_TRAIN_VAL_END:
        raise SystemExit(
            f"--end {args.end} is past train+validation "
            f"({DEV_TRAIN_VAL_END}); test slice/holdout stay untouched")
    df = load_data(args.symbol, "1h", args.start, end=args.end,
                   cache_dir=args.cache_dir)
    daily = load_data(args.symbol, "1d", "2017-08-01", end=args.end,
                      cache_dir=args.cache_dir)
    print(f"1h train+validation: {len(df)} bars "
          f"({df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}); "
          f"daily warm-up {len(daily)} bars; test/holdout untouched")
    result = run_study(df, daily)
    for name, v in result["chained"].items():
        print(f"{name:<18} return {v['total_return_pct']:+8.2f}% "
              f"CAGR {v['cagr_pct']:+6.2f}% Sharpe {v['sharpe']:.2f} "
              f"maxDD {v['max_drawdown_pct']:.2f}% trades {v['trades']} "
              f"fees {v['fees_paid']:.0f} avgW {v['avg_btc_weight_pct']:.1f}%")
    print(f"114d windows: {len(result['windows_114'])}, "
          f"365d windows: {len(result['windows_365'])} (overlapping)")
    for variant, checks in result["gate"].items():
        print(variant, checks)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
