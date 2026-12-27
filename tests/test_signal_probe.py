"""E1 signal probe: purge, IC, gate, planted signal vs noise (offline)."""
import numpy as np
import pandas as pd
import pytest

from signal_probe import (
    block_bootstrap_ci,
    cost_aware_signal,
    fold_mean_block_bootstrap_ci,
    forward_returns,
    gate,
    probe_interval,
    purged_folds,
    spearman_ic,
)


def test_purge_gap_equals_horizon():
    for h in (1, 4, 16, 96):
        for train_end, test_start, test_end in purged_folds(20000, h):
            assert test_start - train_end == h
            assert test_start < test_end


def test_forward_returns_no_lookahead():
    close = np.array([100.0, 110.0, 121.0, 133.1])
    out = forward_returns(close, 1)
    assert out[0] == pytest.approx(np.log(1.1))
    assert np.isnan(out[-1])


def test_ic_planted_and_noise():
    rng = np.random.default_rng(0)
    target = rng.normal(size=2000)
    assert spearman_ic(target + rng.normal(scale=0.1, size=2000), target) > 0.9
    assert abs(spearman_ic(rng.normal(size=2000), target)) < 0.1
    lo, hi = block_bootstrap_ci(target, target, block=16, n_boot=50)
    assert lo > 0.9 and hi <= 1.0


def test_cost_aware_signal_holds_h_bars():
    pred = np.array([0.01, -0.01, -0.01, -0.01, 0.0, 0.01])
    assert cost_aware_signal(pred, h=3).tolist() == [1, 1, 1, 0, 0, 1]
    assert cost_aware_signal(np.full(5, 0.001), h=2).sum() == 0


def _combo(**kw):
    base = {"mean_ic": 0.05, "ic_positive_fold_frac": 1.0,
            "ic_ci95": [0.01, 0.09], "rule_beats_both_fold_frac": 0.8,
            "folds": [{}] * 5}
    base.update(kw)
    return base


def test_gate_each_criterion():
    assert gate(_combo())
    assert not gate(_combo(mean_ic=0.02))
    assert not gate(_combo(ic_positive_fold_frac=0.6))
    assert not gate(_combo(ic_ci95=[-0.01, 0.09]))
    assert not gate(_combo(rule_beats_both_fold_frac=0.4))


def _synthetic_df(n=8000, planted=False, seed=1):
    rng = np.random.default_rng(seed)
    rets = rng.normal(scale=0.001, size=n)
    if planted:
        # Momentum: next return follows the 8-bar trend feature.
        trend = pd.Series(rets).rolling(8).mean().shift(1).fillna(0)
        rets = rets + 0.8 * trend.to_numpy()
    close = 100 * np.exp(np.cumsum(rets))
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=n, freq="15min"),
        "open": close, "high": close * 1.001, "low": close * 0.999,
        "close": close, "volume": rng.uniform(1, 2, n)})


def test_probe_noise_no_signal():
    pytest.importorskip("sklearn")
    results = probe_interval(_synthetic_df(planted=False), "15m")
    assert len(results) == 8
    assert not any(c["gate_signal"] for c in results)


def test_probe_planted_signal_has_positive_ic():
    pytest.importorskip("sklearn")
    results = probe_interval(_synthetic_df(planted=True), "15m")
    ridge_h1 = next(c for c in results
                    if c["model"] == "ridge" and c["horizon_bars"] == 1)
    assert ridge_h1["mean_ic"] > 0.02


def test_fold_mean_ci_matches_mean_ic_statistic():
    # Regression (Codex P2 on PR #37): folds with different prediction
    # scales/levels. Within each fold pred ranks target well, so the
    # fold-mean IC is high; pooled over folds the level shift destroys
    # the pooled Spearman, so a pooled CI can exclude the mean_ic.
    rng = np.random.default_rng(3)
    folds = []
    for level in (0.0, 10.0, 20.0, 30.0, 40.0):
        tgt = rng.normal(size=400)
        pred = level - tgt + rng.normal(scale=0.3, size=400)  # reversed
        folds.append((pred, tgt))
    mean_ic = float(np.mean([spearman_ic(p, t) for p, t in folds]))
    assert mean_ic < -0.8
    lo, hi = fold_mean_block_bootstrap_ci(folds, block=4, n_boot=200)
    assert lo <= mean_ic <= hi
    pooled = block_bootstrap_ci(
        np.concatenate([p for p, _ in folds]),
        np.concatenate([t for _, t in folds]), block=4, n_boot=200)
    # The pooled interval is for a different statistic and need not
    # contain the fold mean -- exactly the inconsistency being fixed.
    assert not (pooled[0] <= mean_ic <= pooled[1])
