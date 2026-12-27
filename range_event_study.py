"""F1: range / mean-reversion event study (brief F, AGENTS.md).

Hypothesis (from E1): the small short-horizon reversal IC concentrates
in extremes. Event: z = (close - SMA_20) / std_20 of close crosses
below -k (first bar of the crossing only), k in {2, 2.5, 3}, signal at
close t, entry at open t+1. Outcome: log return open t+1 -> close t+h,
h in {4, 16, 48, 96}, minus 0.30% round-trip cost, plus excess over
the unconditional forward return over the same h and folds.

Dev data only, first 85% (train+validation); the 2025 test slice and
2026 holdout are never touched. Same 5 folds as E1 (purged_folds test
regions). Events within h bars of a previous counted event are merged.
CI: bootstrap over calendar months, not events (events cluster in
crashes). 3 intervals x 3 k x 4 h = 36 combinations, all reported.

Gate "reversal edge": mean net > 0 AND mean excess > 0, 95% CI of net
excluding 0, net positive in >= 4 of 5 folds, >= 30 events total and
>= 5 per fold, AND a neighbouring combination (adjacent k or h, same
interval) also positive (mean net > 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signal_probe import purged_folds
from trading_ai_project.rl.common import load_data

INTERVALS = ("15m", "1h", "4h")
KS = (2.0, 2.5, 3.0)
HORIZONS = (4, 16, 48, 96)
ROUND_TRIP_COST = 0.0030


def zscore(close: np.ndarray, window: int = 20) -> np.ndarray:
    """(close - SMA_window) / std_window of close, causal, NaN warm-up."""
    s = pd.Series(close, dtype=float)
    sma = s.rolling(window).mean()
    std = s.rolling(window).std()  # ddof=1
    return ((s - sma) / std).to_numpy()


def crossing_events(z: np.ndarray, k: float) -> np.ndarray:
    """Indices t where z crosses below -k (first bar of crossing)."""
    below = z < -k
    prev = np.concatenate(([False], below[:-1]))
    return np.flatnonzero(below & ~prev & np.isfinite(z))


def merge_events(events: np.ndarray, h: int) -> np.ndarray:
    """Drop events within h bars of the previous counted event."""
    kept: list[int] = []
    for t in events:
        if not kept or t - kept[-1] > h:
            kept.append(int(t))
    return np.array(kept, dtype=int)


def outcome_returns(open_: np.ndarray, close: np.ndarray,
                    idx: np.ndarray, h: int) -> np.ndarray:
    """Net log return open t+1 -> close t+h minus round-trip cost."""
    idx = np.asarray(idx)
    return np.log(close[idx + h] / open_[idx + 1]) - ROUND_TRIP_COST


def month_block_bootstrap_ci(months: np.ndarray, values: np.ndarray,
                             n_boot: int = 2000,
                             seed: int = 42) -> tuple[float, float]:
    """95% CI for the mean, resampling calendar months (time blocks)."""
    if len(values) == 0:
        return (float("nan"), float("nan"))
    uniq = np.unique(months)
    groups = [values[months == m] for m in uniq]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        pooled = np.concatenate([groups[i] for i in pick])
        means.append(pooled.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def daily_regime(df: pd.DataFrame) -> np.ndarray:
    """True where prior complete day's close < its daily SMA 200.

    Causal: for a bar on day D only daily closes up to D-1 are used.
    NaN warm-up (first 200 days) counts as False (above/unknown).
    """
    ts = pd.to_datetime(df["timestamp"], utc=True)
    daily = (pd.DataFrame({"day": ts.dt.floor("D"),
                           "close": df["close"].to_numpy()})
             .groupby("day")["close"].last())
    sma200 = daily.rolling(200).mean()
    below = (daily < sma200).shift(1)  # prior complete day only
    mapped = ts.dt.floor("D").map(below)
    return mapped.fillna(False).to_numpy(dtype=bool)


def study_interval(df: pd.DataFrame, interval: str) -> list[dict]:
    """All 12 (k, h) combinations for one interval; df is first 85%."""
    open_ = df["open"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    months_all = (ts.dt.year * 12 + ts.dt.month).to_numpy()
    weekend_all = (ts.dt.day_of_week >= 5).to_numpy()
    below200_all = daily_regime(df)
    z = zscore(close)
    results = []
    for k in KS:
        raw_events = crossing_events(z, k)
        for h in HORIZONS:
            folds = purged_folds(len(df), h)
            fold_rows, ev_idx, ev_net, ev_month = [], [], [], []
            drift_num, drift_den = 0.0, 0
            for _, start, end in folds:
                # outcome close t+h must stay inside the fold
                cand = raw_events[(raw_events >= start)
                                  & (raw_events + h < end)]
                cand = merge_events(cand, h)
                net = outcome_returns(open_, close, cand, h) \
                    if len(cand) else np.array([])
                # unconditional drift: every bar in fold, same outcome
                all_idx = np.arange(start, end - h)
                drift = outcome_returns(open_, close, all_idx, h)
                drift_num += drift.sum()
                drift_den += len(drift)
                fold_rows.append({
                    "events": int(len(cand)),
                    "mean_net_pct": float(net.mean() * 100)
                    if len(net) else None,
                    "hit_rate": float((net > 0).mean())
                    if len(net) else None,
                    "worst_pct": float(net.min() * 100)
                    if len(net) else None,
                })
                ev_idx.append(cand)
                ev_net.append(net)
                ev_month.append(months_all[cand])
            idx = np.concatenate(ev_idx) if ev_idx else np.array([], int)
            net = np.concatenate(ev_net) if ev_net else np.array([])
            months = np.concatenate(ev_month) if ev_month \
                else np.array([], int)
            drift_mean = drift_num / drift_den if drift_den else np.nan
            mean_net = float(net.mean()) if len(net) else float("nan")
            ci = month_block_bootstrap_ci(months, net)

            def breakdown(mask: np.ndarray) -> dict:
                sel = net[mask[idx]] if len(idx) else np.array([])
                return {"events": int(len(sel)),
                        "mean_net_pct": float(sel.mean() * 100)
                        if len(sel) else None}

            results.append({
                "interval": interval, "k": k, "horizon_bars": h,
                "events": int(len(idx)),
                "mean_net_pct": mean_net * 100,
                "mean_excess_pct": (mean_net - drift_mean) * 100,
                "drift_mean_net_pct": drift_mean * 100,
                "hit_rate": float((net > 0).mean()) if len(net) else None,
                "worst_pct": float(net.min() * 100) if len(net) else None,
                "net_ci95_pct": [ci[0] * 100, ci[1] * 100],
                "positive_folds": int(sum(
                    1 for f in fold_rows
                    if f["mean_net_pct"] is not None
                    and f["mean_net_pct"] > 0)),
                "min_events_per_fold": int(min(
                    f["events"] for f in fold_rows)),
                "folds": fold_rows,
                "weekend": breakdown(weekend_all),
                "weekday": breakdown(~weekend_all),
                "below_daily_sma200": breakdown(below200_all),
                "above_daily_sma200": breakdown(~below200_all),
            })
    mark_neighbours_and_gate(results)
    return results


def neighbours(combo: dict, results: list[dict]) -> list[dict]:
    out = []
    for other in results:
        if other is combo or other["interval"] != combo["interval"]:
            continue
        dk = abs(KS.index(other["k"]) - KS.index(combo["k"]))
        dh = abs(HORIZONS.index(other["horizon_bars"])
                 - HORIZONS.index(combo["horizon_bars"]))
        if (dk == 1 and dh == 0) or (dk == 0 and dh == 1):
            out.append(other)
    return out


def gate(combo: dict) -> bool:
    return bool(
        combo["mean_net_pct"] > 0
        and combo["mean_excess_pct"] > 0
        and combo["net_ci95_pct"][0] > 0
        and combo["positive_folds"] >= 4
        and combo["events"] >= 30
        and combo["min_events_per_fold"] >= 5
        and combo["neighbour_positive"])


def mark_neighbours_and_gate(results: list[dict]) -> None:
    for combo in results:
        combo["neighbour_positive"] = any(
            n["mean_net_pct"] > 0 for n in neighbours(combo, results))
        combo["gate_reversal_edge"] = gate(combo)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    all_results = []
    for interval in INTERVALS:
        df = load_data(args.symbol, interval, args.start,
                       cache_dir=args.cache_dir)  # dev only, no holdout
        cut = int(len(df) * 0.85)  # train+validation; test untouched
        dev = df.iloc[:cut].reset_index(drop=True)
        print(f"{interval}: using first 85% = {len(dev)} bars "
              f"({dev['timestamp'].iloc[0].date()} .. "
              f"{dev['timestamp'].iloc[-1].date()}), test slice untouched")
        all_results.extend(study_interval(dev, interval))

    print(f"\n{len(all_results)} combinations tried (multiple testing: "
          f"one marginal pass is not a finding)\n")
    print(f"{'interval':<9}{'k':>5}{'h':>5}{'events':>8}{'mean net%':>11}"
          f"{'excess%':>10}{'CI95 net%':>24}{'pos folds':>11}  gate")
    for c in all_results:
        print(f"{c['interval']:<9}{c['k']:>5}{c['horizon_bars']:>5}"
              f"{c['events']:>8}{c['mean_net_pct']:>11.3f}"
              f"{c['mean_excess_pct']:>10.3f}"
              f"  [{c['net_ci95_pct'][0]:+.3f},{c['net_ci95_pct'][1]:+.3f}]"
              f"{c['positive_folds']:>8}/5  "
              f"{'EDGE' if c['gate_reversal_edge'] else '-'}")
    passing = [c for c in all_results if c["gate_reversal_edge"]]
    print("\nGate:", "REVERSAL EDGE in " + ", ".join(
        f"{c['interval']} k={c['k']} h={c['horizon_bars']}"
        for c in passing) if passing else
        "no combination passes; no reversal edge after costs at "
        "these extremes")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(
            {"combinations": all_results}, indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
