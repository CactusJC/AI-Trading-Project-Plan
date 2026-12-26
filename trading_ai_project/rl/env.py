"""Gymnasium trading environment with honest execution and costs.

Design choices (fixing the old env's known flaws):
- Observations are normalised causal features (see features.py), not raw
  prices, plus position state. No TA-Lib.
- The action chosen after seeing bar *t* executes at bar *t+1*'s open,
  exactly like the backtest engine — no lookahead. The overnight gap
  (close t -> open t+1) is earned by the *previous* position.
- Every position change pays fee + slippage in basis points on the traded
  fraction, so churn is punished at realistic rates (default 10 + 5 bps
  per side, same as the backtest).
- Reward is the log-return of portfolio equity over the bar (optionally
  scaled), not raw currency change, so it is comparable across price
  levels and account sizes. With reward_mode="excess" (brief D5) the
  market's log return over the same bar (close t -> close t+1) is
  subtracted, so always-long earns ~0 minus costs and only timing pays;
  costs are still charged to the agent. Default "absolute" keeps
  earlier runs reproducible.
- Episodes are contiguous windows with a random start (training) or the
  full series (evaluation), so the agent cannot memorise one path. The end
  of a window is reported as `truncated` (a time limit), not `terminated`;
  only a blown-up account (equity <= 1% of start) terminates.

Accounting is fractional/all-in like the backtest engine: position is
-1/0/+1 times current equity. Shorting is available but off by default;
spot accounts cannot short, and it doubles the ways to lose money.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .features import FEATURE_NAMES, WARMUP_BARS, compute_features

# Extra observation entries appended after the market features.
STATE_NAMES = ["position", "bars_in_position_norm", "unrealised_logret_scaled"]


class TradingEnv(gym.Env):
    """Long/flat (optionally short) trading on OHLCV bars."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        episode_length: int | None = 2_016,
        initial_balance: float = 10_000.0,
        allow_short: bool = False,
        random_start: bool = True,
        reward_scale: float = 1.0,
        reward_mode: str = "absolute",
    ):
        super().__init__()
        if len(df) <= WARMUP_BARS + 2:
            raise ValueError(
                f"need more than {WARMUP_BARS + 2} bars, got {len(df)}")
        self.df = df.reset_index(drop=True)
        self.features = compute_features(self.df)
        self.opens = self.df["open"].to_numpy(dtype=float)
        self.closes = self.df["close"].to_numpy(dtype=float)
        self.cost_rate = (fee_bps + slippage_bps) / 10_000.0
        if episode_length is not None:
            if episode_length < 1:
                raise ValueError(
                    f"episode_length must be >= 1 or None, got {episode_length}")
            # Episodes start no earlier than WARMUP_BARS and must end on the
            # last bar at the latest, so clamp instead of failing in reset()
            # (e.g. episode_length=len(df) for a full-slice validation env).
            episode_length = min(episode_length,
                                 len(df) - 1 - WARMUP_BARS)
        self.episode_length = episode_length
        self.initial_balance = float(initial_balance)
        self.allow_short = allow_short
        self.random_start = random_start
        self.reward_scale = float(reward_scale)
        if reward_mode not in ("absolute", "excess"):
            raise ValueError(
                f'reward_mode must be "absolute" or "excess", '
                f'got {reward_mode!r}')
        self.reward_mode = reward_mode
        self._action_to_position = (
            {0: -1, 1: 0, 2: 1} if allow_short else {0: 0, 1: 1})

        self.action_space = spaces.Discrete(len(self._action_to_position))
        obs_dim = len(FEATURE_NAMES) + len(STATE_NAMES)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self._t = WARMUP_BARS
        self._episode_end = len(self.df) - 1
        self._position = 0
        self._bars_in_position = 0
        self._entry_price: float | None = None
        self._equity = self.initial_balance
        self._trades = 0
        self._total_costs = 0.0

    # -- helpers ---------------------------------------------------------
    def _obs(self) -> np.ndarray:
        if self._position != 0 and self._entry_price:
            unrealised = np.log(self.closes[self._t] / self._entry_price)
            unrealised *= self._position
        else:
            unrealised = 0.0
        state = np.array([
            float(self._position),
            min(self._bars_in_position, 200) / 200.0,
            float(np.clip(unrealised * 5, -1, 1)),
        ], dtype=np.float32)
        return np.concatenate([self.features[self._t], state]).astype(np.float32)

    def _info(self) -> dict:
        return {
            "timestamp": self.df["timestamp"].iloc[self._t],
            "equity": self._equity,
            "position": self._position,
            "trades": self._trades,
            "total_costs": self._total_costs,
        }

    # -- gym API ---------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        last_start = len(self.df) - 2
        if self.episode_length is not None:
            last_start = min(last_start, len(self.df) - 1 - self.episode_length)
        if last_start < WARMUP_BARS:
            raise ValueError("not enough bars after warm-up for an episode")
        if self.random_start and last_start > WARMUP_BARS:
            self._t = int(self.np_random.integers(WARMUP_BARS, last_start + 1))
        else:
            self._t = WARMUP_BARS
        self._episode_end = (
            len(self.df) - 1 if self.episode_length is None
            else min(len(self.df) - 1, self._t + self.episode_length))
        self._position = 0
        self._bars_in_position = 0
        self._entry_price = None
        self._equity = self.initial_balance
        self._trades = 0
        self._total_costs = 0.0
        return self._obs(), self._info()

    def step(self, action: int):
        if int(action) not in self._action_to_position:
            raise ValueError(f"invalid action {action}")
        target = self._action_to_position[int(action)]
        t, nxt = self._t, self._t + 1
        equity_before = self._equity

        # 1) Gap close[t] -> open[t+1] belongs to the previous position.
        gap_ret = self.opens[nxt] / self.closes[t] - 1.0
        self._equity *= 1.0 + self._position * gap_ret

        # 2) Execute the position change at open[t+1], paying costs on the
        #    traded fraction (a flip long->short trades 2x equity).
        traded = abs(target - self._position)
        if traded:
            cost = self._equity * traded * self.cost_rate
            self._equity -= cost
            self._total_costs += cost
            if target != 0 and self._position == 0:
                self._trades += 1
                self._entry_price = self.opens[nxt]
                self._bars_in_position = 0
            elif target == 0:
                self._entry_price = None
                self._bars_in_position = 0
            elif np.sign(target) != np.sign(self._position):
                self._trades += 1
                self._entry_price = self.opens[nxt]
                self._bars_in_position = 0
            self._position = target

        # 3) Bar return open[t+1] -> close[t+1] belongs to the new position.
        bar_ret = self.closes[nxt] / self.opens[nxt] - 1.0
        self._equity *= 1.0 + self._position * bar_ret
        if self._position != 0:
            self._bars_in_position += 1

        self._t = nxt
        reward = float(np.log(max(self._equity, 1e-12) / equity_before))
        if self.reward_mode == "excess":
            # Market log return over the same bar the agent just earned
            # (gap close[t]->open[t+1] plus bar open[t+1]->close[t+1]).
            reward -= float(np.log(self.closes[nxt] / self.closes[t]))
        reward *= self.reward_scale
        # Only a blown-up account is a true terminal state. Reaching the
        # episode window's end (or the end of the data) is a time limit:
        # report it as `truncated` so PPO bootstraps the value of the last
        # observation instead of learning that the world ends after
        # `episode_length` bars — the observation carries no time-remaining
        # feature, so treating it as terminal would bias the value function.
        terminated = self._equity <= 0.01 * self.initial_balance
        truncated = (not terminated) and self._t >= self._episode_end
        return self._obs(), reward, bool(terminated), bool(truncated), \
            self._info()
