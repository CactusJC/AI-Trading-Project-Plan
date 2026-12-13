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

import numpy as np
import pandas as pd

from trading_ai_project.backtesting import (
    HOLDOUT_START, append_holdout_log, ema_crossover_signal,
    ema_warmup_bars, format_summary, run_backtest, summarise)
from trading_ai_project.backtesting.engine import BacktestResult
from trading_ai_project.rl.common import (
    INTERVALS, PERIODS_PER_YEAR, load_data, split_time_series)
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


def run_policy(model, df: pd.DataFrame, args) -> tuple[pd.Series, dict]:
    """Deterministic rollout over the full slice; returns equity + info."""
    env = TradingEnv(df, fee_bps=args.fee_bps,
                     slippage_bps=args.slippage_bps, episode_length=None,
                     initial_balance=args.initial,
                     allow_short=args.allow_short, random_start=False)
    obs, info = env.reset(seed=0)
    equities, stamps = [info["equity"]], [info["timestamp"]]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(int(action))
        equities.append(info["equity"])
        stamps.append(info["timestamp"])
        done = terminated or truncated
    return pd.Series(equities, index=pd.DatetimeIndex(stamps),
                     name="equity"), info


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
    5*slow bars of warm-up history first (an EMA seeded only `slow`
    bars back still carries ~13.5% seed weight), then sliced.
    ``history_df`` supplies bars before ``test_df`` for that warm-up;
    without it the EMA baseline stays flat until it has seen 5*slow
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


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        from stable_baselines3 import PPO
    except ImportError:
        sys.exit("stable-baselines3 not installed. Install with:\n"
                 "    pip install -r requirements-rl.txt")
    df = load_data(args.symbol, args.interval, args.start, args.end,
                   args.cache_dir, holdout=args.holdout)
    if args.holdout:
        # Holdout bars only, preceded by WARMUP_BARS of dev history so the
        # feature warm-up does not eat holdout bars. The policy curve then
        # starts exactly at the holdout start.
        holdout_mask = df["timestamp"] >= pd.Timestamp(HOLDOUT_START, tz="UTC")
        if not holdout_mask.any():
            sys.exit("No holdout bars loaded; is a complete 2026 month "
                     "published yet?")
        first = int(holdout_mask.idxmax())
        test_start = max(0, first - WARMUP_BARS)
        test_df = df.iloc[test_start:].reset_index(drop=True)
        history_df = df.iloc[:test_start]
        print(f"\nEvaluating on HOLDOUT {HOLDOUT_START}.."
              f"{test_df['timestamp'].iloc[-1].date()}: "
              f"{int(holdout_mask.sum())} bars (run will be logged)")
    else:
        _train, _val, test_df = split_time_series(df)
        history_df = df.iloc[:len(df) - len(test_df)]
        print(f"\nEvaluating on untouched test slice: {len(test_df)} bars")

    model = PPO.load(args.model, device="cpu")
    equity, info = run_policy(model, test_df, args)
    ppy = PERIODS_PER_YEAR[args.interval]

    agent_result = BacktestResult(equity=equity, trades=[],
                                  initial_balance=args.initial)
    agent_metrics = summarise(agent_result, ppy)
    agent_metrics["num_trades"] = info["trades"]
    print()
    print(format_summary("PPO agent (out-of-sample)", agent_metrics))
    print(f"  total costs paid: {info['total_costs']:,.2f}")

    benchmark, ema_result = aligned_baselines(test_df, args, history_df)
    print()
    print(format_summary("Buy and hold", summarise(benchmark, ppy)))
    print()
    print(format_summary("EMA 20/50 baseline", summarise(ema_result, ppy)))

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
