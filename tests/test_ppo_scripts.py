"""Regression tests for the Codex review findings on PR #16.

(a) The validation env in train_ppo.py used episode_length=len(val_df),
    which made TradingEnv.reset() raise before PPO ever started.
(b) evaluate_ppo.py compared the policy curve (starting after feature
    warm-up) with baselines over the full test slice, i.e. different dates.

Synthetic data only; no network, no torch/SB3.
"""
import argparse

import numpy as np
import pandas as pd
import pytest

import evaluate_ppo
import train_ppo
from trading_ai_project.rl.env import TradingEnv
from trading_ai_project.rl.features import WARMUP_BARS


def make_df(n=600):
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n,
                                   freq="15min", tz="UTC"),
        "open": opens,
        "high": np.maximum(opens, closes) * 1.001,
        "low": np.minimum(opens, closes) * 0.999,
        "close": closes,
        "volume": np.full(n, 100.0),
    })


def train_args():
    return argparse.Namespace(fee_bps=10.0, slippage_bps=5.0,
                              episode_length=2_016, allow_short=False,
                              reward_scale=1.0)


def eval_args():
    return argparse.Namespace(fee_bps=10.0, slippage_bps=5.0,
                              allow_short=False, initial=10_000.0)


def test_validation_env_full_slice_resets_and_runs():
    val_df = make_df(400)
    # Exactly how train_one_seed builds the validation env now.
    env = train_ppo.make_env(val_df, train_args(), seed=0, rank=0,
                             random_start=False, episode_length=None)()
    obs, info = env.reset(seed=0)
    assert info["timestamp"] == val_df["timestamp"].iloc[WARMUP_BARS]
    steps, done = 0, False
    while not done:
        _obs, _r, terminated, truncated, info = env.step(0)
        done = terminated or truncated
        steps += 1
    assert steps == len(val_df) - 1 - WARMUP_BARS
    assert info["timestamp"] == val_df["timestamp"].iloc[-1]


def test_callback_freq_counts_total_timesteps_across_envs():
    # SB3 callbacks fire once per vec-env step (= n_envs timesteps), so a
    # 50k-timestep frequency with 16 envs must be 3125 callback calls.
    assert train_ppo.callback_freq(50_000, 16) == 3_125
    assert train_ppo.callback_freq(50_000, 1) == 50_000
    assert train_ppo.callback_freq(10, 16) == 1  # never 0
    # Default settings give several evaluations in a 1M-step run.
    freq = train_ppo.callback_freq(50_000, 16)
    assert 1_000_000 // (freq * 16) >= 10


def test_env_clamps_oversized_episode_length():
    df = make_df(400)
    # The old validation parameterisation must no longer explode in reset.
    env = TradingEnv(df, episode_length=len(df), random_start=False)
    assert env.episode_length == len(df) - 1 - WARMUP_BARS
    env.reset(seed=0)
    with pytest.raises(ValueError):
        TradingEnv(df, episode_length=0)


class FlatModel:
    def predict(self, obs, deterministic=True):
        return 0, None


def test_baselines_cover_same_timestamps_as_policy():
    test_df = make_df(600)
    equity, _info = evaluate_ppo.run_policy(FlatModel(), test_df, eval_args())
    benchmark, ema_result = evaluate_ppo.aligned_baselines(
        test_df, eval_args())
    for curve in (benchmark.equity, ema_result.equity):
        assert len(curve) == len(equity)
        assert curve.index.equals(equity.index)
    assert equity.index[0] == test_df["timestamp"].iloc[WARMUP_BARS]
    assert equity.index[-1] == test_df["timestamp"].iloc[-1]
    # All curves start at the initial balance on the same bar.
    assert equity.iloc[0] == pytest.approx(10_000.0)
    assert benchmark.equity.iloc[0] == pytest.approx(10_000.0)
    assert ema_result.equity.iloc[0] == pytest.approx(10_000.0)


def test_window_breakdown_pairs_on_timestamp(capsys):
    test_df = make_df(600)
    equity, _info = evaluate_ppo.run_policy(FlatModel(), test_df, eval_args())
    benchmark, _ema = evaluate_ppo.aligned_baselines(test_df, eval_args())
    # Benchmark with extra earlier bars prepended: positional pairing would
    # compare different dates; timestamp pairing must ignore the extras.
    extra = pd.Series([1.0, 2.0, 3.0],
                      index=pd.date_range("2023-12-31", periods=3,
                                          freq="15min", tz="UTC"))
    padded = pd.concat([extra, benchmark.equity])
    evaluate_ppo.window_breakdown(equity, padded, window_bars=100)
    out = capsys.readouterr().out
    first_window = str(equity.index[0].date())
    assert first_window in out
    assert "2023-12-31" not in out
