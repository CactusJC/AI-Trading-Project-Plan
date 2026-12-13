#!/usr/bin/env python3
"""Walk-forward / out-of-sample test of the EMA crossover.

Parameters are re-chosen on each rolling train window and judged only on
the following test window, so the result shows what the strategy would
have done without seeing the future. Compare with the in-sample numbers
from backtest_montecarlo.py: a big gap means overfitting.

Examples:
    python walkforward.py                          # BTCUSDT 1d, 2020-2025
    python walkforward.py --mc                     # + Monte Carlo on OOS returns
    python walkforward.py --train-bars 730 --test-bars 182 --plot wf.png

Data comes from data.binance.vision (no API key). Research tooling, not
financial advice; past performance does not predict future results.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

from trading_ai_project.backtesting import (
    HOLDOUT_START,
    PERIODS_PER_YEAR,
    append_holdout_log,
    download_klines,
    format_monte_carlo,
)
from trading_ai_project.backtesting.engine import ema_warmup_bars
from trading_ai_project.backtesting.walkforward import (
    format_walk_forward,
    holdout_slice_summary,
    monte_carlo_oos,
    walk_forward,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1d", choices=sorted(PERIODS_PER_YEAR))
    ap.add_argument("--start", default="2020-01-01",
                    help="first train-window bar; earlier bars are "
                         "loaded as indicator warm-up only")
    ap.add_argument("--history-start", default="2017-08-01",
                    help="warm-up history start for daily data (first "
                         "BTCUSDT month on Binance is 2017-08); these "
                         "bars never count in metrics/trades/Sharpe. "
                         "Intraday loads just enough bars before "
                         "--start for the slowest grid candidate.")
    ap.add_argument("--end", default=None,
                    help="default: 2025-12-31 (dev) or last complete "
                         "month with --holdout; dev end is clamped to "
                         "2025-12-31")
    ap.add_argument("--holdout", action="store_true",
                    help="extend the walk-forward into the fresh 2026+ "
                         "holdout; the run is logged to "
                         "runs/holdout_log.jsonl")
    ap.add_argument("--train-bars", type=int, default=730,
                    help="train window in bars (default 730 = 2y of daily)")
    ap.add_argument("--test-bars", type=int, default=182,
                    help="test window in bars (default 182 = ~6mo of daily)")
    ap.add_argument("--initial", type=float, default=10_000.0)
    ap.add_argument("--fee-bps", type=float, default=10.0, help="fee per side, bps")
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--mc", action="store_true",
                    help="Monte Carlo (circular block bootstrap) on the "
                         "chained out-of-sample returns")
    ap.add_argument("--mc-sims", type=int, default=2_000)
    ap.add_argument("--mc-block-size", type=int, default=20)
    ap.add_argument("--mc-seed", type=int, default=42)
    ap.add_argument("--plot", default=None, help="optional PNG path for OOS curves")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    # Warm-up history (brief C1): daily loads from 2017-08-01 so even
    # EMA x/200 has full 3*slow warm-up before the first (2020) train
    # window and is eligible in every fold. Intraday only needs
    # ema_warmup_bars(200)+1 bars before --start; loading years of
    # 15m bars as warm-up would be wasteful. History bars feed the
    # indicator only -- fold structure and OOS windows are unchanged.
    if args.interval == "1d":
        history_start = min(start, date.fromisoformat(args.history_start))
    else:
        bar_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30,
                       "1h": 60, "4h": 240}[args.interval]
        need = timedelta(minutes=bar_minutes * (ema_warmup_bars(200) + 2))
        # download_klines takes a date and keeps bars from that
        # date's midnight, so round the history start down to whole
        # days (plus one spare day) or the loaded history could be
        # up to a day shorter than the warm-up actually needed.
        history_start = start - need - timedelta(days=1)
    df, quality = download_klines(
        args.symbol, args.interval,
        history_start,
        date.fromisoformat(args.end) if args.end else None,
        cache_dir=args.cache_dir, holdout=args.holdout,
    )
    history_bars = int((df["timestamp"].dt.date < start).sum())
    if args.holdout and quality.end.date() < HOLDOUT_START:
        raise SystemExit("No holdout bars loaded; is a complete 2026 "
                         "month published yet?")
    print(f"Data: {args.symbol} {args.interval}, {quality.rows} bars, "
          f"{quality.start.date()} .. {quality.end.date()}, "
          f"missing bars: {quality.missing_bars} "
          f"({quality.missing_pct:.3f}%)")
    print(f"Warm-up history: {history_bars} bars before {start} "
          f"(indicator only, never counted in metrics)")
    if quality.gap_report():
        print(f"  {quality.gap_report()}")
    print(f"Walk-forward: train {args.train_bars} bars, "
          f"test {args.test_bars} bars, EMA grid fast 5/10/20/30 x "
          f"slow 30/50/100/200, chosen on train Sharpe\n")

    result = walk_forward(
        df, train_bars=args.train_bars, test_bars=args.test_bars,
        initial_balance=args.initial, fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        periods_per_year=PERIODS_PER_YEAR[args.interval],
        history_bars=history_bars,
    )
    print(format_walk_forward(result))
    mc = None
    if args.mc:
        mc = monte_carlo_oos(result, n_sims=args.mc_sims,
                             block_size=args.mc_block_size,
                             seed=args.mc_seed)
        print()
        print(format_monte_carlo(mc, args.initial,
                                 label="out-of-sample"))
    if args.holdout:
        # Log holdout-only metrics: the full OOS summary mixes the
        # already-seen dev folds with the fresh holdout.
        holdout_metrics = holdout_slice_summary(
            result, HOLDOUT_START, PERIODS_PER_YEAR[args.interval])
        hs = holdout_metrics["strategy"]
        print(f"\nHoldout only ({HOLDOUT_START}..): "
              f"{hs['total_return_pct']:+.1f}%, Sharpe {hs['sharpe']:.2f}, "
              f"max drawdown -{hs['max_drawdown_pct']:.1f}% "
              f"(buy & hold "
              f"{holdout_metrics['buy_and_hold']['total_return_pct']:+.1f}%)")
        log_path = append_holdout_log({
            "script": "walkforward.py", "symbol": args.symbol,
            "interval": args.interval, "args": vars(args),
            "metrics": {"holdout": holdout_metrics,
                        "oos_full_dev_plus_holdout": result.oos_summary,
                        **({"monte_carlo_oos": {
                            "n_sims": mc.n_sims,
                            "final_equity_percentiles":
                                mc.final_equity_percentiles,
                            "max_drawdown_percentiles":
                                mc.max_drawdown_percentiles,
                            "prob_loss": mc.prob_loss,
                            "prob_ruin": mc.prob_ruin,
                        }} if mc is not None else {})},
        })
        print(f"Holdout run logged to {log_path}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(result.oos_equity.index, result.oos_equity.values,
                label="Strategy (out-of-sample)")
        ax.plot(result.oos_benchmark_equity.index,
                result.oos_benchmark_equity.values, label="Buy and hold")
        for fold in result.folds[1:]:
            ax.axvline(fold.test_start, color="grey", alpha=0.3, linewidth=0.8)
        ax.set_yscale("log")
        ax.set_ylabel("Equity (log scale)")
        ax.set_title("Walk-forward out-of-sample equity (vertical lines = folds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"\nPlot saved to {args.plot}")


if __name__ == "__main__":
    main()
