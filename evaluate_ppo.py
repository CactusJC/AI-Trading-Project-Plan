#!/usr/bin/env python3
"""Evaluate a trained PPO model out-of-sample vs honest baselines.

Examples:
    python evaluate_ppo.py --model runs/ppo/seed_0/best/best_model.zip
    python evaluate_ppo.py --model runs/ppo/seed_0/final_model.zip \
        --interval 15m --window-days 30

The model is run deterministically over the untouched test slice (same
chronological split as train_ppo.py) and compared with buy-and-hold and
the EMA 20/50 crossover from the backtesting package, all with identical
fees/slippage. A per-window breakdown shows whether performance is
consistent or came from one lucky stretch. No live trading, no orders.

If the agent does not beat the EMA baseline out-of-sample, it has not
learned anything worth trading — that is the most common outcome.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from trading_ai_project.backtesting import (
    HOLDOUT_START,
    append_holdout_log,
    ema_crossover_signal,
    ema_warmup_bars,
    format_summary,
    run_backtest,
    summarise,
)
from trading_ai_project.backtesting.engine import BacktestResult
from trading_ai_project.rl.common import (
    INTERVALS,
    PERIODS_PER_YEAR,
    check_feature_version,
    load_data,
    split_time_series,
)
from trading_ai_project.rl.env import TradingEnv
from trading_ai_project.rl.features import WARMUP_BARS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="path to SB3 model .zip")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="15m", choices=INTERVALS)
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=None,
                    help="default: 2025-12-31 (dev) or last complete "
                         "month with --holdout; dev end is clamped to "
                         "2025-12-31")
    ap.add_argument("--holdout", action="store_true",
                    help="evaluate on the fresh 2026+ holdout instead of "
                         "the dev test slice; the run is logged to "
                         "runs/holdout_log.jsonl")
    ap.add_argument("--fee-bps", type=float, default=10.0)
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--allow-short", action="store_true",
                    help="must match how the model was trained")
    ap.add_argument("--initial", type=float, default=10_000.0)
    ap.add_argument("--window-days", type=int, default=30,
                    help="per-window breakdown length in days")
    ap.add_argument("--cache-dir", default="data/cache")
    return ap.parse_args(argv)


def apply_exit_cost(equity: pd.Series, position: int, fee_bps: float,
                    slippage_bps: float) -> tuple[pd.Series, float]:
    """Charge closing an open position at the final bar (reporting only).

    The backtest baselines close any open position at the final close
    and pay fee+slippage on that fill (see engine.run_backtest). A
    policy rollout that simply stops would dodge that cost and look
    artificially better, so deduct the same cost from the last equity
    point. This never feeds back into training rewards.
    Returns (adjusted equity, exit cost paid).
    """
    if position == 0 or len(equity) == 0:
        return equity, 0.0
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    exit_cost = float(equity.iloc[-1]) * abs(position) * cost_rate
    adjusted = equity.copy()
    adjusted.iloc[-1] -= exit_cost
    return adjusted, exit_cost


def run_policy(model, df: pd.DataFrame, args) -> tuple[pd.Series, dict]:
    """Deterministic rollout over the full slice; returns equity + info.

    The final equity point is net of the exit cost for closing any
    position still open at the end, exactly like the baselines
    (``info["exit_cost"]``; included in ``info["total_costs"]``).
    """
    env = TradingEnv(df, fee_bps=args.fee_bps,
                     slippage_bps=args.slippage_bps, episode_length=None,
                     initial_balance=args.initial,
                     allow_short=args.allow_short, random_start=False)
    obs, info = env.reset(seed=0)
    equities, stamps = [info["equity"]], [info["timestamp"]]
    long_bars = steps = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(int(action))
        equities.append(info["equity"])
        stamps.append(info["timestamp"])
        steps += 1
        long_bars += info["position"] == 1
        done = terminated or truncated
    equity = pd.Series(equities, index=pd.DatetimeIndex(stamps),
                       name="equity")
    equity, exit_cost = apply_exit_cost(
        equity, info["position"], args.fee_bps, args.slippage_bps)
    info = {**info, "equity": float(equity.iloc[-1]),
            "exposure_pct": 100.0 * long_bars / steps if steps else 0.0,
            "exit_cost": exit_cost,
            "total_costs": info["total_costs"] + exit_cost}
    return equity, info


def window_breakdown(equity: pd.Series, benchmark: pd.Series,
                     window_bars: int) -> None:
    # Pair rows on timestamp, never on position: the curves must cover the
    # exact same bars for the comparison to mean anything.
    paired = pd.concat([equity.rename("agent"),
                        benchmark.rename("benchmark")],
                       axis=1, join="inner").dropna()
    print(f"\nPer-window returns ({window_bars} bars each):")
    print(f"{'window start':<14}{'agent':>10}{'buy&hold':>10}")
    for i in range(0, len(paired) - 1, window_bars):
        j = min(i + window_bars, len(paired) - 1)
        if j <= i:
            break
        agent_ret = paired["agent"].iloc[j] / paired["agent"].iloc[i] - 1
        bench_ret = (paired["benchmark"].iloc[j]
                     / paired["benchmark"].iloc[i] - 1)
        print(f"{str(paired.index[i].date()):<14}"
              f"{agent_ret * 100:>+9.1f}%{bench_ret * 100:>+9.1f}%")


def aligned_baselines(test_df: pd.DataFrame, args,
                      history_df: pd.DataFrame | None = None):
    """Buy-and-hold and EMA curves over the policy's exact horizon.

    The policy starts at bar WARMUP_BARS (feature warm-up) with the initial
    balance and first executes at the next bar's open. Baselines computed
    over the full test slice would cover earlier dates, so slice them to
    the same bars: buy-and-hold via an always-long signal (buys at the
    same first executable open as the policy), EMA signal computed with
    3*slow bars of warm-up history first (an EMA seeded only `slow`
    bars back still carries ~13.5% seed weight), then sliced.
    ``history_df`` supplies bars before ``test_df`` for that warm-up;
    without it the EMA baseline stays flat until it has seen 3*slow
    bars of the test slice itself.
    Returns (benchmark, ema_result) with equity indexed by the same
    timestamps as run_policy's equity curve.
    """
    aligned = test_df.iloc[WARMUP_BARS:].reset_index(drop=True)
    always_long = pd.Series(1, index=aligned.index)
    benchmark = run_backtest(aligned, always_long, args.initial,
                             args.fee_bps, args.slippage_bps)
    need = max(0, ema_warmup_bars(50) + 1 - WARMUP_BARS)
    if history_df is not None and need:
        signal_df = pd.concat([history_df.iloc[-need:], test_df],
                              ignore_index=True)
        offset = len(signal_df) - len(test_df) + WARMUP_BARS
    else:
        signal_df, offset = test_df, WARMUP_BARS
    signal = ema_crossover_signal(signal_df, 20, 50).iloc[offset:]
    signal.index = aligned.index
    ema_result = run_backtest(aligned, signal, args.initial,
                              args.fee_bps, args.slippage_bps)
    return benchmark, ema_result


def evaluation_slice(df: pd.DataFrame, holdout: bool):
    """(test_df, history_df) for dev test slice or the 2026 holdout.

    Holdout: 2026+ bars only, preceded by WARMUP_BARS of dev history so
    the feature warm-up does not eat holdout bars; the policy curve then
    starts exactly at the holdout start. Dev: the untouched test slice
    of the chronological 70/15/15 split.
    """
    if holdout:
        holdout_mask = df["timestamp"] >= pd.Timestamp(HOLDOUT_START, tz="UTC")
        if not holdout_mask.any():
            raise ValueError("No holdout bars loaded; is a complete 2026 "
                             "month published yet?")
        first = int(holdout_mask.idxmax())
        test_start = max(0, first - WARMUP_BARS)
        return (df.iloc[test_start:].reset_index(drop=True),
                df.iloc[:test_start])
    _train, _val, test_df = split_time_series(df)
    return test_df, df.iloc[:len(df) - len(test_df)]


def evaluate_model(model, test_df: pd.DataFrame, history_df, args) -> dict:
    """Policy + aligned baselines on one slice; metrics for all three.

    Baselines do not depend on the model, but recomputing them here
    keeps one code path for evaluate_ppo.py and evaluate_seeds.py;
    they are cheap next to a policy rollout.
    """
    equity, info = run_policy(model, test_df, args)
    ppy = PERIODS_PER_YEAR[args.interval]
    agent_result = BacktestResult(equity=equity, trades=[],
                                  initial_balance=args.initial)
    agent_metrics = summarise(agent_result, ppy)
    agent_metrics["num_trades"] = info["trades"]
    agent_metrics["exposure_pct"] = info["exposure_pct"]
    benchmark, ema_result = aligned_baselines(test_df, args, history_df)
    return {
        "equity": equity, "info": info, "agent": agent_metrics,
        "benchmark": benchmark, "ema_result": ema_result,
        "buy_and_hold": summarise(benchmark, ppy),
        "ema_20_50": summarise(ema_result, ppy),
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        from stable_baselines3 import PPO
    except ImportError:
        sys.exit("stable-baselines3 not installed. Install with:\n"
                 "    pip install -r requirements-rl.txt")
    try:
        check_feature_version(args.model)
    except ValueError as exc:
        sys.exit(str(exc))
    df = load_data(args.symbol, args.interval, args.start, args.end,
                   args.cache_dir, holdout=args.holdout)
    try:
        test_df, history_df = evaluation_slice(df, args.holdout)
    except ValueError as exc:
        sys.exit(str(exc))
    if args.holdout:
        print(f"\nEvaluating on HOLDOUT {HOLDOUT_START}.."
              f"{test_df['timestamp'].iloc[-1].date()} (run will be logged)")
    else:
        print(f"\nEvaluating on untouched test slice: {len(test_df)} bars")

    model = PPO.load(args.model, device="cpu")
    result = evaluate_model(model, test_df, history_df, args)
    equity, info = result["equity"], result["info"]
    agent_metrics = result["agent"]
    benchmark, ema_result = result["benchmark"], result["ema_result"]
    ppy = PERIODS_PER_YEAR[args.interval]
    print()
    print(format_summary("PPO agent (out-of-sample)", agent_metrics))
    print(f"  total costs paid: {info['total_costs']:,.2f} "
          f"(incl. exit cost {info['exit_cost']:,.2f})")
    print()
    print(format_summary("Buy and hold", result["buy_and_hold"]))
    print()
    print(format_summary("EMA 20/50 baseline", result["ema_20_50"]))

    bars_per_day = max(ppy // 365, 1)
    window_breakdown(equity, benchmark.equity,
                     args.window_days * bars_per_day)
    print("\nReminder: one test period, one seed. Compare across seeds "
          "and periods before believing any of this.")
    if args.holdout:
        log_path = append_holdout_log({
            "script": "evaluate_ppo.py", "model": args.model,
            "symbol": args.symbol, "interval": args.interval,
            "args": vars(args),
            "metrics": {"agent": agent_metrics,
                        "buy_and_hold": summarise(benchmark, ppy),
                        "ema_20_50": summarise(ema_result, ppy)},
        })
        print(f"Holdout run logged to {log_path}")


if __name__ == "__main__":
    main()
