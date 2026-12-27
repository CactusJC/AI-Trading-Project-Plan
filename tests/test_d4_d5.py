"""D4/D5: excess reward semantics + collapse-diagnosis summaries."""
import json

import numpy as np
import pandas as pd
import pytest

from diagnose_collapse import diagnose_seed, summarise_evaluations
from trading_ai_project.rl.env import TradingEnv
from trading_ai_project.rl.features import WARMUP_BARS


def rising_df(n=600, step=1.01):
    closes = 100.0 * step ** np.arange(n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": closes, "high": closes, "low": closes,
        "close": closes, "volume": 1.0})


def rollout_reward(env, action, steps=5):
    env.reset(seed=0)
    return sum(env.step(action)[1] for _ in range(steps))


def test_excess_always_long_earns_about_zero_minus_costs():
    df = rising_df()
    absolute = rollout_reward(
        TradingEnv(df, episode_length=50, random_start=False), 1)
    excess = rollout_reward(
        TradingEnv(df, episode_length=50, random_start=False,
                   reward_mode="excess"), 1)
    assert absolute > 0.035  # first gap is earned flat, then ~1%/bar
    # Entry cost (15 bps) plus the first bar's gap, earned flat before
    # the entry fill at open t+1, remain; after that always-long ~0.
    assert excess == pytest.approx(-np.log(1.01) - 0.0015, abs=1e-4)


def test_excess_flat_earns_minus_market():
    df = rising_df()
    excess = rollout_reward(
        TradingEnv(df, episode_length=50, random_start=False,
                   reward_mode="excess"), 0)
    assert excess == pytest.approx(-5 * np.log(1.01), abs=1e-9)


def test_absolute_default_unchanged_and_bad_mode_rejected():
    df = rising_df()
    env = TradingEnv(df, episode_length=50, random_start=False)
    assert env.reward_mode == "absolute"
    with pytest.raises(ValueError):
        TradingEnv(df, reward_mode="sharpe")


def test_summarise_evaluations_best_first_tie():
    out = summarise_evaluations(
        np.array([50_000, 100_000, 150_000]),
        np.array([[1.0], [3.0], [3.0]]))
    assert out["best_eval_index"] == 1
    assert out["best_timestep"] == 100_000
    assert out["first_reward"] == 1.0 and out["last_reward"] == 3.0


def test_diagnose_seed_reads_npz_and_config(tmp_path):
    seed = tmp_path / "seed_0"
    (seed / "eval").mkdir(parents=True)
    np.savez(seed / "eval" / "evaluations.npz",
             timesteps=np.array([50_000, 100_000]),
             results=np.array([[0.5], [0.25]]),
             ep_lengths=np.array([[10], [10]]))
    (seed / "config.json").write_text(json.dumps(
        {"reward": "excess", "ent_coef": 0.02}))
    out = diagnose_seed(seed, args=type("A", (), {"with_exposure": False})())
    assert out["validation"]["best_eval_index"] == 0
    assert out["reward_mode"] == "excess"
    assert out["entropy"] == [] and out["checkpoint_exposure"] is None


def test_warmup_constant_sane():
    assert WARMUP_BARS > 0


def test_diagnose_excludes_stale_checkpoints(tmp_path):
    import os
    import time

    from diagnose_collapse import current_run_checkpoints
    seed = tmp_path / "seed_0"
    (seed / "checkpoints").mkdir(parents=True)
    old = seed / "checkpoints" / "ppo_1000000_steps.zip"
    new = seed / "checkpoints" / "ppo_25000_steps.zip"
    old.write_bytes(b"x")
    past = time.time() - 86400
    os.utime(old, (past, past))
    (seed / "config.json").write_text("{}")
    new.write_bytes(b"x")
    assert current_run_checkpoints(seed) == [new]
