#!/usr/bin/env python3
"""Evaluate every trained PPO seed on the same out-of-sample slice.

Examples:
    python evaluate_seeds.py
    python evaluate_seeds.py --runs-dir runs/ppo --interval 15m
    python evaluate_seeds.py --holdout   # 2026 holdout; run is logged

Discovers ``<runs-dir>/seed_*/best/best_model.zip`` (the layout
train_ppo.py writes), runs each model deterministically over the same
untouched test slice with the same aligned buy-and-hold and EMA 20/50
baselines as evaluate_ppo.py (identical costs, including the exit cost
for a position still open at the end), and reports the spread across
seeds instead of one lucky number.

Verdict rule (explicit, so it cannot be negotiated after seeing the
numbers; brief D1, superseding C3): "inconclusive" with fewer than
5 seeds; "degenerate (constant policy)" if a majority of seeds barely
trade (exposure <5% or >95% of test bars long, or fewer than 10
trades); "edge" only if a strict majority of seeds AND the median
seed beat buy-and-hold, cash (flat, 0%) and EMA 20/50 on BOTH total
return and Sharpe; otherwise "no edge". C3 compared only against EMA,
a strawman on 15m whose trade costs alone sink it, so the first real
run (#32) scored "edge" with near-constant policies. No live trading,
no orders.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import evaluate_ppo
from trading_ai_project.backtesting import HOLDOUT_START, append_holdout_log
from trading_ai_project.rl.common import (
    INTERVALS,
    check_feature_version,
    load_data,
)

SEED_RE = re.compile(r"seed_(\d+)$")

# Below this many seeds no verdict is issued at all (brief C3/D1):
# with 3 seeds a "strict majority" is 2 lucky runs.
MIN_SEEDS_FOR_VERDICT = 5

# Degenerate-policy bounds (brief D1): a seed long on <5% or >95% of
# test bars, or entering fewer than 10 trades, is a constant policy.
MIN_EXPOSURE_PCT = 5.0
MAX_EXPOSURE_PCT = 95.0
MIN_TRADES = 10
CASH = {"total_return_pct": 0.0, "sharpe": 0.0}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs/ppo",
                    help="directory containing seed_*/best/best_model.zip")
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
                    help="must match how the models were trained")
    ap.add_argument("--initial", type=float, default=10_000.0)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--json-out", default=None,
                    help="also write per-seed rows (incl. exposure_pct), "
                         "summary and baselines as JSON to this path")
    return ap.parse_args(argv)


def discover_seed_models(runs_dir: str | Path) -> list[tuple[int, Path]]:
    """[(seed, model_path)] for seed_*/best/best_model.zip, seed order."""
    runs_dir = Path(runs_dir)
    found = []
    if runs_dir.is_dir():
        for seed_dir in runs_dir.iterdir():
            match = SEED_RE.match(seed_dir.name)
            model = seed_dir / "best" / "best_model.zip"
            if match and model.is_file():
                found.append((int(match.group(1)), model))
    return sorted(found)


def _median_iqr(values) -> dict:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {"median": float(median), "q1": float(q1), "q3": float(q3),
            "iqr": float(q3 - q1)}


def is_constant_policy(row: dict) -> bool:
    """True if a seed barely traded (brief D1 degenerate check).

    ``exposure_pct`` may be absent in result rows recorded before D1;
    the trade count alone then decides (the #32 seeds made 0-5 trades,
    so they are constant policies either way).
    """
    if row["num_trades"] < MIN_TRADES:
        return True
    exposure = row.get("exposure_pct")
    return exposure is not None and not (
        MIN_EXPOSURE_PCT <= exposure <= MAX_EXPOSURE_PCT)


def summarise_seeds(rows: list[dict], ema_metrics: dict,
                    buy_hold_metrics: dict) -> dict:
    """Spread across seeds + the explicit verdict (brief D1).

    ``rows`` are per-seed metric dicts (total_return_pct, sharpe,
    max_drawdown_pct, num_trades, exposure_pct). "inconclusive"
    below MIN_SEEDS_FOR_VERDICT seeds; then the degenerate check: a
    majority of constant policies is "degenerate (constant policy)",
    never "edge". "edge" requires a strict majority of seeds AND
    the median seed beating buy-and-hold, cash and EMA 20/50 on
    BOTH total return and Sharpe; otherwise "no edge". The
    per-criterion booleans are returned so the report (and the
    holdout log) show exactly which criterion failed.
    """
    if not rows:
        raise ValueError("no seed results to summarise")
    returns = [r["total_return_pct"] for r in rows]
    sharpes = [r["sharpe"] for r in rows]
    baselines = {"ema": ema_metrics, "buy_and_hold": buy_hold_metrics,
                 "cash": CASH}
    base_ret = max(m["total_return_pct"] for m in baselines.values())
    base_sharpe = max(m["sharpe"] for m in baselines.values())
    beating = {
        name: sum(1 for r in rows
                  if r["total_return_pct"] > m["total_return_pct"]
                  and r["sharpe"] > m["sharpe"])
        for name, m in baselines.items()}
    beating_all = sum(
        1 for r in rows
        if r["total_return_pct"] > base_ret and r["sharpe"] > base_sharpe)
    constant = sum(1 for r in rows if is_constant_policy(r))
    return_stats = _median_iqr(returns)
    sharpe_stats = _median_iqr(sharpes)
    criteria = {
        "enough_seeds": len(rows) >= MIN_SEEDS_FOR_VERDICT,
        "majority_not_constant_policy": constant * 2 <= len(rows),
        "majority_beats_all_baselines_return_and_sharpe":
            beating_all * 2 > len(rows),
        "median_beats_all_baselines_return":
            return_stats["median"] > base_ret,
        "median_beats_all_baselines_sharpe":
            sharpe_stats["median"] > base_sharpe,
    }
    if not criteria["enough_seeds"]:
        verdict = "inconclusive"
    elif not criteria["majority_not_constant_policy"]:
        verdict = "degenerate (constant policy)"
    elif all(criteria.values()):
        verdict = "edge"
    else:
        verdict = "no edge"
    summary = {
        "n_seeds": len(rows),
        "return_pct": return_stats,
        "sharpe": sharpe_stats,
        "max_drawdown_pct": _median_iqr(
            [r["max_drawdown_pct"] for r in rows]),
        "seeds_beating_ema": sum(
            1 for r in returns if r > ema_metrics["total_return_pct"]),
        "seeds_beating_ema_sharpe": sum(
            1 for s in sharpes if s > ema_metrics["sharpe"]),
        "seeds_beating_ema_return_and_sharpe": beating["ema"],
        "seeds_beating_buy_and_hold": sum(
            1 for r in returns
            if r > buy_hold_metrics["total_return_pct"]),
        "seeds_beating_buy_and_hold_return_and_sharpe":
            beating["buy_and_hold"],
        "seeds_beating_cash_return_and_sharpe": beating["cash"],
        "seeds_beating_all_baselines_return_and_sharpe": beating_all,
        "constant_policy_seeds": constant,
        "ema_return_pct": ema_metrics["total_return_pct"],
        "ema_sharpe": ema_metrics["sharpe"],
        "buy_and_hold_return_pct": buy_hold_metrics["total_return_pct"],
        "buy_and_hold_sharpe": buy_hold_metrics["sharpe"],
        "cash_return_pct": CASH["total_return_pct"],
        "cash_sharpe": CASH["sharpe"],
        "verdict_criteria": criteria,
        "verdict": verdict,
    }
    exposures = [r["exposure_pct"] for r in rows
                 if r.get("exposure_pct") is not None]
    if exposures:
        summary["exposure_pct"] = _median_iqr(exposures)
    return summary
    if not criteria["enough_seeds"]:
        verdict = "inconclusive"
    elif all(criteria.values()):
        verdict = "edge"
    else:
        verdict = "no edge"
    return {
        "n_seeds": len(rows),
        "return_pct": return_stats,
        "sharpe": sharpe_stats,
        "max_drawdown_pct": _median_iqr(
            [r["max_drawdown_pct"] for r in rows]),
        "seeds_beating_ema": beating_ema,
        "seeds_beating_ema_sharpe": beating_ema_sharpe,
        "seeds_beating_ema_return_and_sharpe": beating_ema_both,
        "seeds_beating_buy_and_hold": beating_bh,
        "ema_return_pct": ema_ret,
        "ema_sharpe": ema_sharpe,
        "buy_and_hold_return_pct": bh_ret,
        "verdict_criteria": criteria,
        "verdict": verdict,
    }


def format_report(rows: list[dict], summary: dict) -> str:
    lines = [
        f"{'seed':<8}{'return':>10}{'Sharpe':>9}{'max DD':>10}"
        f"{'trades':>8}{'exposure':>10}  vs EMA / vs B&H",
    ]
    for row in rows:
        exposure = row.get("exposure_pct")
        exposure_txt = (f"{exposure:>9.1f}%" if exposure is not None
                        else f"{'n/a':>10}")
        lines.append(
            f"{row['seed']:<8}{row['total_return_pct']:>+9.1f}%"
            f"{row['sharpe']:>9.2f}{-row['max_drawdown_pct']:>+9.1f}%"
            f"{row['num_trades']:>8}{exposure_txt}  "
            f"{'beat' if row['total_return_pct'] > summary['ema_return_pct'] else 'lost'} / "
            f"{'beat' if row['total_return_pct'] > summary['buy_and_hold_return_pct'] else 'lost'}")
    for label, key, unit in (("return", "return_pct", "%"),
                             ("Sharpe", "sharpe", ""),
                             ("max drawdown", "max_drawdown_pct", "%")):
        stats = summary[key]
        sign = "-" if key == "max_drawdown_pct" else ""
        lines.append(
            f"median {label}: {sign}{stats['median']:.2f}{unit}  "
            f"(IQR {sign}{stats['q1']:.2f}..{sign}{stats['q3']:.2f}{unit})")
    lines.append(
        f"EMA 20/50 return: {summary['ema_return_pct']:+.1f}%  "
        f"Sharpe: {summary['ema_sharpe']:.2f}  "
        f"buy-and-hold: {summary['buy_and_hold_return_pct']:+.1f}%  "
        f"Sharpe: {summary['buy_and_hold_sharpe']:.2f}  cash: +0.0%")
    lines.append(
        f"seeds beating EMA 20/50: return "
        f"{summary['seeds_beating_ema']}/{summary['n_seeds']}, Sharpe "
        f"{summary['seeds_beating_ema_sharpe']}/{summary['n_seeds']}, "
        f"both {summary['seeds_beating_ema_return_and_sharpe']}/"
        f"{summary['n_seeds']}  beating buy-and-hold: "
        f"{summary['seeds_beating_buy_and_hold']}/{summary['n_seeds']}  "
        f"beating all baselines on both: "
        f"{summary['seeds_beating_all_baselines_return_and_sharpe']}/"
        f"{summary['n_seeds']}  constant-policy seeds: "
        f"{summary['constant_policy_seeds']}/{summary['n_seeds']}")
    criteria = summary["verdict_criteria"]
    lines.append(
        f"Verdict: {summary['verdict']} "
        f"({summary['n_seeds']} seeds; edge requires >= "
        f"{MIN_SEEDS_FOR_VERDICT} seeds, no constant-policy majority, "
        f"a strict majority beating buy-and-hold, cash and EMA 20/50 "
        f"on both return and Sharpe, and the median seed beating all "
        f"three on both)")
    for label, key in (
            (f"at least {MIN_SEEDS_FOR_VERDICT} seeds", "enough_seeds"),
            ("no constant-policy majority",
             "majority_not_constant_policy"),
            ("strict majority beats all baselines on return and Sharpe",
             "majority_beats_all_baselines_return_and_sharpe"),
            ("median return beats all baselines",
             "median_beats_all_baselines_return"),
            ("median Sharpe beats all baselines",
             "median_beats_all_baselines_sharpe")):
        lines.append(f"  [{'x' if criteria[key] else ' '}] {label}")
    return "\n".join(lines)


def evaluate_seed_models(models, test_df, history_df, args):
    """Run loaded [(seed, path, model)] over one slice.

    Returns (rows, summary, baselines) reusing evaluate_ppo's aligned
    baselines and exit-cost accounting for every seed.
    """
    rows, baselines = [], None
    for seed, path, model in models:
        result = evaluate_ppo.evaluate_model(model, test_df, history_df,
                                             args)
        rows.append({"seed": seed, "model": str(path), **result["agent"]})
        baselines = (result["ema_20_50"], result["buy_and_hold"])
    ema_metrics, buy_hold_metrics = baselines
    summary = summarise_seeds(rows, ema_metrics, buy_hold_metrics)
    return rows, summary, baselines


def main(argv=None) -> int:
    args = parse_args(argv)
    discovered = discover_seed_models(args.runs_dir)
    if not discovered:
        print(f"No seed models found under {args.runs_dir}/seed_*/best/"
              f"best_model.zip.\nTrain first, e.g.:\n"
              f"    python train_ppo.py --seeds 0 1 2 3 4 --n-envs 8\n"
              f"or point --runs-dir at the directory train_ppo.py wrote "
              f"to.", file=sys.stderr)
        return 2
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("stable-baselines3 not installed. Install with:\n"
              "    pip install -r requirements-rl.txt", file=sys.stderr)
        return 2

    try:
        for _seed, path in discovered:
            check_feature_version(path)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    df = load_data(args.symbol, args.interval, args.start, args.end,
                   args.cache_dir, holdout=args.holdout)
    try:
        test_df, history_df = evaluate_ppo.evaluation_slice(
            df, args.holdout)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.holdout:
        print(f"\nEvaluating {len(discovered)} seed(s) on HOLDOUT "
              f"{HOLDOUT_START}..{test_df['timestamp'].iloc[-1].date()} "
              f"(run will be logged)")
    else:
        print(f"\nEvaluating {len(discovered)} seed(s) on untouched test "
              f"slice: {len(test_df)} bars")

    models = [(seed, path, PPO.load(str(path), device="cpu"))
              for seed, path in discovered]
    rows, summary, (ema_metrics, buy_hold_metrics) = evaluate_seed_models(
        models, test_df, history_df, args)
    print()
    print(format_report(rows, summary))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"seeds": rows, "summary": summary,
             "ema_20_50": ema_metrics,
             "buy_and_hold": buy_hold_metrics}, indent=2))
        print(f"Per-seed results written to {args.json_out}")
    if args.holdout:
        log_path = append_holdout_log({
            "script": "evaluate_seeds.py",
            "models": [str(path) for _seed, path in discovered],
            "symbol": args.symbol, "interval": args.interval,
            "args": vars(args),
            "metrics": {"seeds": rows, "summary": summary,
                        "ema_20_50": ema_metrics,
                        "buy_and_hold": buy_hold_metrics},
        })
        print(f"Holdout run logged to {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
