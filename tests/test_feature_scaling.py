"""A6: interval-independent feature scaling + FEATURE_VERSION guard."""
import json

import numpy as np
import pandas as pd
import pytest

from trading_ai_project.rl.common import check_feature_version
from trading_ai_project.rl.features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    WARMUP_BARS,
    compute_features,
)


def make_df(n=900, daily_vol=0.03, seed=0):
    """Synthetic bars with daily-scale volatility (v1 saturated here)."""
    rng = np.random.default_rng(seed)
    logret = rng.normal(0, daily_vol, n)
    close = 100 * np.exp(np.cumsum(logret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, daily_vol, n)) * close
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="D",
                                   tz="UTC"),
        "open": open_, "close": close,
        "high": np.maximum(open_, close) + spread / 2,
        "low": np.minimum(open_, close) - spread / 2,
        "volume": rng.uniform(10, 100, n),
    })


def test_no_saturation_at_daily_volatility():
    feats = compute_features(make_df())
    usable = feats[WARMUP_BARS:]
    assert np.isfinite(usable).all()
    for name in ("volatility_ratio", "close_vs_ema20", "close_vs_ema50",
                 "ema20_vs_ema50", "range_pct"):
        col = usable[:, FEATURE_NAMES.index(name)]
        # V1 pinned volatility at 1.0 on daily bars; v2 must vary and
        # spend most bars strictly inside the clip bounds.
        assert col.std() > 0.01, name
        assert (np.abs(col) < 0.999).mean() > 0.8, name


def test_same_scaling_at_low_volatility():
    # 15m-scale volatility: features should live in the same range,
    # not collapse toward zero like fixed-multiplier scaling would.
    feats = compute_features(make_df(daily_vol=0.002, seed=1))
    usable = feats[WARMUP_BARS:]
    col = usable[:, FEATURE_NAMES.index("close_vs_ema50")]
    assert col.std() > 0.01
    assert (np.abs(col) < 0.999).mean() > 0.8


def test_features_are_causal():
    df = make_df()
    feats = compute_features(df)
    mutated = df.copy()
    mutated.loc[600:, ["open", "high", "low", "close"]] *= 5
    feats2 = compute_features(mutated)
    np.testing.assert_array_equal(feats[:600], feats2[:600])


def test_warmup_covers_ema50_seed():
    assert WARMUP_BARS >= 5 * 50
    feats = compute_features(make_df())
    assert (feats[:WARMUP_BARS] == 0).all()
    assert (feats[WARMUP_BARS] != 0).any()


def _write_model(tmp_path, config):
    seed_dir = tmp_path / "seed_0"
    (seed_dir / "best").mkdir(parents=True)
    model = seed_dir / "best" / "best_model.zip"
    model.write_bytes(b"fake")
    if config is not None:
        (seed_dir / "config.json").write_text(json.dumps(config))
    return model


def test_feature_version_round_trip(tmp_path):
    model = _write_model(tmp_path, {"feature_version": FEATURE_VERSION})
    check_feature_version(model)  # must not raise


def test_feature_version_mismatch_refused(tmp_path):
    model = _write_model(tmp_path, {"feature_version": 1})
    with pytest.raises(ValueError, match="feature version 1"):
        check_feature_version(model)


def test_missing_config_counts_as_version_1(tmp_path):
    model = _write_model(tmp_path, None)
    with pytest.raises(ValueError, match="feature version 1"):
        check_feature_version(model)
    model = _write_model(tmp_path / "b", {"seed": 0})
    with pytest.raises(ValueError, match="feature version 1"):
        check_feature_version(model)


def test_stale_models_removed_before_config_rewrite(tmp_path):
    from train_ppo import remove_stale_models

    seed_dir = tmp_path / "seed_0"
    (seed_dir / "best").mkdir(parents=True)
    (seed_dir / "best" / "best_model.zip").write_bytes(b"v1")
    (seed_dir / "final_model.zip").write_bytes(b"v1")
    remove_stale_models(seed_dir)
    assert not (seed_dir / "best" / "best_model.zip").exists()
    assert not (seed_dir / "final_model.zip").exists()
