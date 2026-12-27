"""E1: supervised signal probe (brief E, AGENTS.md).

Cheap check whether the PPO observation features (rl.features v2, no
agent-state features) predict forward returns at all, before spending
more RL compute. Dev data only, and only the train+validation part
(first 85%): the 2025 test slice and the 2026 holdout are never
touched here.

Per (interval, horizon, model): purged walk-forward folds (purge gap
of h bars between train end and fold start, because forward-return
targets overlap), Spearman IC + hit rate per fold, IC 95% CI via
block bootstrap (blocks >= h bars), and a cost-aware long/cash rule
(long only when predicted h-bar return exceeds the ~0.30% round-trip
cost, hold at least h bars) backtested with run_backtest against
buy-and-hold and cash at identical costs.

Gate "signal": mean IC > 0.02, IC > 0 in >= 75% of folds, 95% CI
excluding 0, AND the rule beating BOTH buy-and-hold and cash on
return and Sharpe in a majority of folds. All combinations tried are
reported; a single marginal pass among many is not a finding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trading_ai_project.backtesting.constants import PERIODS_PER_YEAR
from trading_ai_project.backtesting.engine import buy_and_hold, run_backtest
from trading_ai_project.backtesting.metrics import summarise
from trading_ai_project.rl.common import load_data
from trading_ai_project.rl.features import FEATURE_NAMES, WARMUP_BARS, compute_features

HORIZONS = {"15m": (1, 4, 16, 96), "1h": (1, 4, 24), "4h": (1, 6)}
MODELS = ("ridge", "hgb")
ROUND_TRIP_COST = 0.0030  # 2 x (10 bps fee + 5 bps slippage)
N_FOLDS = 5


def forward_returns(close: np.ndarray, h: int) -> np.ndarray:
    """log(close[t+h]/close[t]); NaN where the target is unavailable."""
    out = np.full(len(close), np.nan)
    out[:-h] = np.log(close[h:] / close[:-h])
    return out


def purged_folds(n: int, h: int, n_folds: int = N_FOLDS,
                 warmup: int = WARMUP_BARS) -> list[tuple[int, int, int]]:
    """Expanding walk-forward folds over rows [warmup, n).

    Returns (train_end, test_start, test_end) index triples. The test
    region is the second half of the usable rows, split into n_folds;
    train ends h bars before test_start (purge), so no training target
    overlaps the fold.
    """
    usable = n - warmup
    test_region = usable // 2
    fold_len = test_region // n_folds
    if fold_len < 50:
        raise ValueError(f"not enough rows for {n_folds} folds: n={n}")
    folds = []
    first_test = n - fold_len * n_folds
    for i in range(n_folds):
        test_start = first_test + i * fold_len
        test_end = test_start + fold_len
        folds.append((test_start - h, test_start, test_end))
    return folds


def spearman_ic(pred: np.ndarray, target: np.ndarray) -> float:
    """Spearman rank correlation; 0.0 for constant inputs."""
    if len(pred) < 3 or np.std(pred) == 0 or np.std(target) == 0:
        return 0.0
    rp = pd.Series(pred).rank().to_numpy()
    rt = pd.Series(target).rank().to_numpy()
    return float(np.corrcoef(rp, rt)[0, 1])


def block_bootstrap_ci(pred: np.ndarray, target: np.ndarray, block: int,
                       n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% CI for Spearman IC via circular block bootstrap.

    Resamples blocks of (rank(pred), rank(target)) pairs and takes the
    Pearson correlation of the resampled ranks -- the standard fast
    approximation to re-ranking every resample.
    """
    n = len(pred)
    block = max(int(block), 1)
    rp = pd.Series(pred).rank().to_numpy()
    rt = pd.Series(target).rank().to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    ics = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + offsets) % n).ravel()[:n]
        a, b = rp[idx], rt[idx]
        if a.std() == 0 or b.std() == 0:
            ics.append(0.0)
        else:
            ics.append(float(np.corrcoef(a, b)[0, 1]))
    lo, hi = np.percentile(ics, [2.5, 97.5])
    return float(lo), float(hi)

def fold_mean_block_bootstrap_ci(folds: list[tuple[np.ndarray, np.ndarray]],
                                 block: int, n_boot: int = 1000,
                                 seed: int = 42) -> tuple[float, float]:
    """95% CI for the unweighted mean of per-fold Spearman ICs.

    The E1 gate thresholds mean_ic (unweighted fold mean), so the CI
    must be for that same statistic -- not for a pooled Spearman over
    concatenated OOS predictions, which weights folds by size and
    mixes fold-level rank shifts (Codex P2 on PR #37: mean IC 0.0267
    with a pooled CI upper bound of 0.0193). Each resample block-
    bootstraps (rank(pred), rank(target)) pairs within every fold,
    computes that fold's IC, and averages over folds.
    """
    ranked = [(pd.Series(pred).rank().to_numpy(),
               pd.Series(tgt).rank().to_numpy()) for pred, tgt in folds]
    block = max(int(block), 1)
    offsets = np.arange(block)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        fold_ics = []
        for rp, rt in ranked:
            n = len(rp)
            starts = rng.integers(0, n, size=int(np.ceil(n / block)))
            idx = ((starts[:, None] + offsets) % n).ravel()[:n]
            a, b = rp[idx], rt[idx]
            fold_ics.append(0.0 if a.std() == 0 or b.std() == 0
                            else float(np.corrcoef(a, b)[0, 1]))
        means.append(float(np.mean(fold_ics)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def fit_predict(model: str, x_train, y_train, x_test) -> np.ndarray:
    """Fixed settings, no tuning outside the train fold."""
    if model == "ridge":
        # Closed-form ridge (alpha=1.0 on standardised features);
        # numpy only, so the probe tests run in CI without sklearn.
        mu, sd = x_train.mean(0), x_train.std(0)
        sd[sd == 0] = 1.0
        xtr = (x_train - mu) / sd
        xte = (x_test - mu) / sd
        y_mu = y_train.mean()
        a = xtr.T @ xtr + 1.0 * np.eye(xtr.shape[1])
        w = np.linalg.solve(a, xtr.T @ (y_train - y_mu))
        return xte @ w + y_mu
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        est = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=3,
            min_samples_leaf=50, random_state=42)
        est.fit(x_train, y_train)
        return est.predict(x_test)
    raise ValueError(f"unknown model {model!r}")


def cost_aware_signal(pred: np.ndarray, h: int,
                      threshold: float = ROUND_TRIP_COST) -> np.ndarray:
    """Long only when predicted h-bar return > round-trip cost.

    Once long, hold at least h bars; after that, exit when the
    prediction no longer clears the threshold.
    """
    signal = np.zeros(len(pred), dtype=int)
    held = 0
    for t, p in enumerate(pred):
        if held == 0:
            if p > threshold:
                held = 1
        elif held < h:
            held += 1
        elif p <= threshold:
            held = 0
        else:
            held += 1
        signal[t] = 1 if held else 0
    return signal


def gate(combo: dict) -> bool:
    """E1 gate, exactly as pre-registered in AGENTS.md."""
    folds = combo["folds"]
    return bool(
        combo["mean_ic"] > 0.02
        and combo["ic_positive_fold_frac"] >= 0.75
        and combo["ic_ci95"][0] > 0
        and combo["rule_beats_both_fold_frac"] > 0.5
        and len(folds) >= 4)


def probe_interval(df: pd.DataFrame, interval: str) -> list[dict]:
    """All (horizon, model) combinations for one interval.

    df must already be restricted to train+validation (first 85%).
    """
    feats = compute_features(df).astype(float)
    close = df["close"].to_numpy(dtype=float)
    results = []
    for h in HORIZONS[interval]:
        target = forward_returns(close, h)
        folds_idx = purged_folds(len(df), h)
        for model in MODELS:
            fold_rows = []
            oos_pred, oos_target = [], []
            for train_end, test_start, test_end in folds_idx:
                tr = slice(WARMUP_BARS, train_end)
                te = slice(test_start, test_end)
                pred = fit_predict(model, feats[tr], target[tr], feats[te])
                tgt = target[te]
                ok = np.isfinite(tgt)
                oos_pred.append(pred[ok])
                oos_target.append(tgt[ok])
                fold_df = df.iloc[test_start:test_end].reset_index(drop=True)
                signal = pd.Series(cost_aware_signal(pred, h))
                rule = summarise(run_backtest(fold_df, signal),
                                 PERIODS_PER_YEAR[interval])
                bh = summarise(buy_and_hold(fold_df),
                               PERIODS_PER_YEAR[interval])
                fold_rows.append({
                    "ic": spearman_ic(pred[ok], tgt[ok]),
                    "hit_rate": float(np.mean(np.sign(pred[ok]) == np.sign(tgt[ok]))),
                    "rule_return_pct": rule["total_return_pct"],
                    "rule_sharpe": rule["sharpe"],
                    "rule_exposure_pct": float(signal.mean() * 100),
                    "rule_trades": rule["num_trades"],
                    "bh_return_pct": bh["total_return_pct"],
                    "bh_sharpe": bh["sharpe"],
                    "beats_both": bool(
                        rule["total_return_pct"] > bh["total_return_pct"]
                        and rule["total_return_pct"] > 0
                        and rule["sharpe"] > bh["sharpe"]
                        and rule["sharpe"] > 0),
                })
            combo = {
                "interval": interval, "horizon_bars": h, "model": model,
                "folds": fold_rows,
                "mean_ic": float(np.mean([f["ic"] for f in fold_rows])),
                "ic_positive_fold_frac": float(
                    np.mean([f["ic"] > 0 for f in fold_rows])),
                "ic_ci95": list(fold_mean_block_bootstrap_ci(
                    list(zip(oos_pred, oos_target)), block=h)),
                "rule_beats_both_fold_frac": float(
                    np.mean([f["beats_both"] for f in fold_rows])),
            }
            combo["gate_signal"] = gate(combo)
            results.append(combo)
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    all_results = []
    for interval in HORIZONS:
        df = load_data(args.symbol, interval, args.start,
                       cache_dir=args.cache_dir)  # dev only, no holdout
        cut = int(len(df) * 0.85)  # train+validation; test untouched
        dev = df.iloc[:cut].reset_index(drop=True)
        print(f"{interval}: using first 85% = {len(dev)} bars "
              f"({dev['timestamp'].iloc[0].date()} .. "
              f"{dev['timestamp'].iloc[-1].date()}), test slice untouched")
        all_results.extend(probe_interval(dev, interval))

    print(f"\n{len(all_results)} combinations tried "
          f"(multiple testing: one marginal pass is not a finding)\n")
    print(f"{'interval':<9}{'h':>5} {'model':<6}{'mean IC':>9}"
          f"{'CI95':>22}{'IC>0':>7}{'beats':>7}  gate")
    for c in all_results:
        print(f"{c['interval']:<9}{c['horizon_bars']:>5} {c['model']:<6}"
              f"{c['mean_ic']:>9.4f}"
              f"  [{c['ic_ci95'][0]:+.4f},{c['ic_ci95'][1]:+.4f}]"
              f"{c['ic_positive_fold_frac']:>7.0%}"
              f"{c['rule_beats_both_fold_frac']:>7.0%}  "
              f"{'SIGNAL' if c['gate_signal'] else '-'}")
    passing = [c for c in all_results if c["gate_signal"]]
    print("\nGate:", "SIGNAL in " + ", ".join(
        f"{c['interval']} h={c['horizon_bars']} {c['model']}"
        for c in passing) if passing else
        "no combination passes; no exploitable signal in these "
        "features after costs")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"features": FEATURE_NAMES, "combinations": all_results},
            indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
