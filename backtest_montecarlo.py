#!/usr/bin/env python3
"""Run an EMA-crossover backtest + Monte Carlo on Binance public data.

Examples:
    python backtest_montecarlo.py                      # BTCUSDT 1d, 2020-2025
    python backtest_montecarlo.py --interval 1h --start 2023-01-01
    python backtest_montecarlo.py --fast 10 --slow 30 --plot report.png

Data comes from data.binance.vision (no API key). This is research tooling,
not financial advice; past performance does not predict future results.
"""
from __future__ import annotations

import argparse
from datetime import date

from trading_ai_project.backtesting import (
    block_bootstrap,
    buy_and_hold,
    download_klines,
    ema_crossover_signal,
    format_monte_carlo,
    format_summary,
    run_backtest,
    summarise,
)

PERIODS_PER_YEAR = {"1d": 365, "4h": 365 * 6, "1h": 365 * 24, "1m": 365 * 24 * 60}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1d", choices=sorted(PERIODS_PER_YEAR))
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--fast", type=int, default=20)
    ap.add_argument("--slow", type=int, default=50)
    ap.add_argument("--initial", type=float, default=10_000.0)
    ap.add_argument("--fee-bps", type=float, default=10.0, help="fee per side, bps")
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--sims", type=int, default=2_000)
    ap.add_argument("--block-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--plot", default=None, help="optional PNG path for equity curves")
    args = ap.parse_args()

    df, quality = download_klines(
        args.symbol, args.interval,
        date.fromisoformat(args.start), date.fromisoformat(args.end),
        cache_dir=args.cache_dir,
    )
    print(f"Data: {args.symbol} {args.interval}, {quality.rows} bars, "
          f"{quality.start.date()} .. {quality.end.date()}, "
          f"duplicates removed: {quality.duplicates_removed}, "
          f"missing bars: {quality.missing_bars} "
          f"({quality.missing_pct:.3f}%)")
    if quality.gap_report():
        print(f"  {quality.gap_report()}")
    print(f"Configurations tried: 1 (single EMA {args.fast}/{args.slow}, "
          f"no parameter search -- if you picked these after trying "
          f"others, that selection is not in these numbers)")

    signal = ema_crossover_signal(df, args.fast, args.slow)
    strategy = run_backtest(df, signal, args.initial, args.fee_bps, args.slippage_bps)
    benchmark = buy_and_hold(df, args.initial, args.fee_bps, args.slippage_bps)
    ppy = PERIODS_PER_YEAR[args.interval]
    print()
    print(format_summary(f"EMA {args.fast}/{args.slow} crossover", summarise(strategy, ppy)))
    print()
    print(format_summary("Buy and hold", summarise(benchmark, ppy)))
    print()
    returns = strategy.equity.pct_change().dropna()
    mc = block_bootstrap(returns, args.initial, n_sims=args.sims,
                         block_size=args.block_size, seed=args.seed)
    print(format_monte_carlo(mc, args.initial, label="in-sample"))
    print("Note: in-sample Monte Carlo resamples the same period the "
          "parameters were chosen on; for out-of-sample Monte Carlo use "
          "walkforward.py --mc.")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(strategy.equity.index, strategy.equity.values,
                label=f"EMA {args.fast}/{args.slow}")
        ax.plot(benchmark.equity.index, benchmark.equity.values, label="Buy and hold")
        ax.set_yscale("log")
        ax.set_ylabel("Equity (log scale)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"\nPlot saved to {args.plot}")


if __name__ == "__main__":
    main()
