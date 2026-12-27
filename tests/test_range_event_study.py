"""F1 event study: crossing, merging, gate, planted reversal vs noise."""
import numpy as np
import pandas as pd
import pytest

from range_event_study import (
    crossing_events,
    gate,
    merge_events,
    month_block_bootstrap_ci,
    outcome_returns,
    study_interval,
    zscore,
)


def _df(close, start="2021-01-01", freq="15min"):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=len(close), freq=freq,
                                   tz="UTC"),
        "open": close, "high": close, "low": close, "close": close,
        "volume": 1.0})


def test_crossing_first_bar_only():
    z = np.array([0.0, -1.0, -2.5, -3.0, -2.5, -1.0, -2.5, 0.0])
    assert crossing_events(z, 2.0).tolist() == [2, 6]
    assert crossing_events(z, 3.0).tolist() == []


def test_merge_events_within_h():
    assert merge_events(np.array([10, 12, 30, 31, 60]), h=16).tolist() \
        == [10, 30, 60]
    assert merge_events(np.array([], dtype=int), h=4).tolist() == []


def test_outcome_entry_next_open_minus_cost():
    open_ = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    close = np.array([100.0, 100.0, 100.0, 100.0, 110.0])
    out = outcome_returns(open_, close, np.array([0]), h=4)
    assert out[0] == pytest.approx(np.log(1.1) - 0.003)


def test_zscore_causal_no_lookahead():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
    z1 = zscore(close)
    close2 = close.copy()
    close2[300:] *= 2
    z2 = zscore(close2)
    assert np.allclose(z1[:300], z2[:300], equal_nan=True)


def test_month_bootstrap_ci():
    months = np.repeat(np.arange(12), 10)
    lo, hi = month_block_bootstrap_ci(months, np.full(120, 0.01),
                                      n_boot=50)
    assert lo == hi == pytest.approx(0.01)
    rng = np.random.default_rng(1)
    lo, hi = month_block_bootstrap_ci(months, rng.normal(0, 0.01, 120),
                                      n_boot=200)
    assert lo < 0 < hi


def _combo(**kw):
    base = {"mean_net_pct": 0.5, "mean_excess_pct": 0.4,
            "net_ci95_pct": [0.1, 0.9], "positive_folds": 5,
            "events": 100, "min_events_per_fold": 10,
            "neighbour_positive": True}
    base.update(kw)
    return base


def test_gate_all_criteria():
    assert gate(_combo())
    for bad in ({"mean_net_pct": -0.1}, {"mean_excess_pct": 0.0},
                {"net_ci95_pct": [-0.1, 0.9]}, {"positive_folds": 3},
                {"events": 29}, {"min_events_per_fold": 4},
                {"neighbour_positive": False}):
        assert not gate(_combo(**bad)), bad


def test_planted_reversal_beats_noise():
    rng = np.random.default_rng(2)
    n = 30000
    rets = rng.normal(0, 0.005, n)
    # plant reversal: after a sharp drop, next bars drift back up
    for t in range(100, n - 100):
        if rets[t] < -0.02:
            rets[t + 1:t + 17] += 0.004
    close = 100 * np.exp(np.cumsum(rets))
    res = study_interval(_df(close), "15m")
    assert len(res) == 12
    best = max(res, key=lambda c: c["mean_net_pct"])
    assert best["events"] > 0 and best["mean_net_pct"] > 0
    noise = study_interval(
        _df(100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))), "15m")
    assert not any(c["gate_reversal_edge"] for c in noise)
