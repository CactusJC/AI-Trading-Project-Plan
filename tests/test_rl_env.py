"""Env tests on synthetic data: no network, no torch/SB3 needed."""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.rl.env import TradingEnv
from trading_ai_project.rl.features import (
    FEATURE_NAMES, WARMUP_BARS, compute_features)


def make_df(closes, opens=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes.copy() if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(closes),
                                   freq="15min", tz="UTC"),
        "open": opens,
        "high": np.maximum(opens, closes) * 1.001,
        "low": np.minimum(opens, closes) * 0.999,
        "close": closes,
        "volume": np.full(len(closes), 100.0),
    })


def flat_df(n=400, price=100.0):
    return make_df(np.full(n, price))


def test_features_causal_and_normalised():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 400)))
    df = make_df(closes)
    feats = compute_features(df)
    assert feats.shape == (400, len(FEATURE_NAMES))
    assert np.abs(feats).max() <= 1.0
    # Mutating the future must not change past features.
    df2 = df.copy()
    df2.loc[300:, ["open", "high", "low", "close"]] *= 2
    feats2 = compute_features(df2)
    np.testing.assert_allclose(feats[:300], feats2[:300])


def test_observation_shape_and_range():
    env = TradingEnv(flat_df(), episode_length=50, random_start=False)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    assert info["equity"] == env.initial_balance
    assert env.action_space.n == 2  # flat/long by default


def test_costs_charged_on_entry_flat_price():
    env = TradingEnv(flat_df(), fee_bps=10, slippage_bps=5,
                     episode_length=50, random_start=False)
    env.reset(seed=0)
    _obs, reward, _term, _trunc, info = env.step(1)  # go long, price flat
    expected = np.log(1 - 15 / 10_000)
    assert reward == pytest.approx(expected, rel=1e-6)
    assert info["trades"] == 1
    assert info["total_costs"] == pytest.approx(10_000 * 15 / 10_000)
    # Staying long on a flat price: no further costs, zero reward.
    _obs, reward, *_rest, info = env.step(1)
    assert reward == pytest.approx(0.0, abs=1e-12)


def test_reward_matches_known_price_move():
    closes = np.full(400, 100.0)
    opens = np.full(400, 100.0)
    # Bar right after reset point doubles open->close.
    closes[WARMUP_BARS + 1] = 200.0
    closes[WARMUP_BARS + 2:] = 200.0
    opens[WARMUP_BARS + 2:] = 200.0
    env = TradingEnv(make_df(closes, opens), fee_bps=0, slippage_bps=0,
                     episode_length=50, random_start=False)
    env.reset(seed=0)
    _obs, reward, *_ = env.step(1)
    assert reward == pytest.approx(np.log(2.0), rel=1e-9)


def test_no_lookahead_gap_belongs_to_previous_position():
    closes = np.full(400, 100.0)
    opens = np.full(400, 100.0)
    # Price gaps up at the open of the bar after reset: a flat agent who
    # decides "long" now must NOT earn that gap (it executes at that open).
    opens[WARMUP_BARS + 1:] = 150.0
    closes[WARMUP_BARS + 1:] = 150.0
    env = TradingEnv(make_df(closes, opens), fee_bps=0, slippage_bps=0,
                     episode_length=50, random_start=False)
    env.reset(seed=0)
    _obs, reward, *_ = env.step(1)
    assert reward == pytest.approx(0.0, abs=1e-12)


def test_episode_terminates_and_random_start_deterministic():
    env = TradingEnv(flat_df(600), episode_length=20, random_start=True)
    obs1, info1 = env.reset(seed=7)
    obs2, info2 = env.reset(seed=7)
    assert info1["timestamp"] == info2["timestamp"]
    np.testing.assert_allclose(obs1, obs2)
    done, steps = False, 0
    while not done:
        _obs, _r, terminated, truncated, _info = env.step(0)
        done = terminated or truncated
        steps += 1
        assert steps <= 25
    assert steps == 20
    # The window end is a time limit, not a terminal state.
    assert truncated and not terminated


def test_blown_up_account_terminates_not_truncates():
    closes = np.full(400, 100.0)
    opens = np.full(400, 100.0)
    closes[WARMUP_BARS + 1] = 0.5  # long position loses 99.5% in one bar
    env = TradingEnv(make_df(closes, opens), fee_bps=0, slippage_bps=0,
                     episode_length=50, random_start=False)
    env.reset(seed=0)
    _obs, _r, terminated, truncated, info = env.step(1)
    assert terminated and not truncated
    assert info["equity"] <= 0.01 * env.initial_balance


def test_allow_short_action_space_and_profit():
    closes = np.full(400, 100.0)
    opens = np.full(400, 100.0)
    closes[WARMUP_BARS + 1] = 50.0
    closes[WARMUP_BARS + 2:] = 50.0
    opens[WARMUP_BARS + 2:] = 50.0
    env = TradingEnv(make_df(closes, opens), fee_bps=0, slippage_bps=0,
                     episode_length=50, random_start=False, allow_short=True)
    assert env.action_space.n == 3
    env.reset(seed=0)
    _obs, reward, *_ = env.step(0)  # short, price halves open->close
    assert reward == pytest.approx(np.log(1.5), rel=1e-9)
