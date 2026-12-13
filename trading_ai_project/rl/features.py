"""Causal, normalised observation features for the RL trading env.

Every feature at bar *t* uses only data up to and including bar *t*, so a
policy acting on the observation at *t* can never peek at the future.
Features are scaled to roughly [-1, 1] (clipped) so PPO sees stable inputs
regardless of the absolute price level — the main flaw of the old env,
which fed raw prices/indicators to the network. No TA-Lib needed.

Feature version 2 (A6): every scale is relative to rolling volatility
instead of a fixed constant, so the same feature means the same thing on
15m and on 1d bars. Version 1 divided volatility by a fixed 0.005 (it
saturated at 1.0 on daily bars) and used fixed multipliers for the EMA
distances and range. Models trained on version 1 must not be evaluated
with version 2 observations; train_ppo.py records FEATURE_VERSION in
config.json and the evaluators refuse a mismatch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_VERSION = 2

# 5x the slowest EMA span (50), matching the backtest warm-up rule: after
# 5*span bars the EMA seed price carries only ~e^-10 weight, so features at
# the first usable bar are not biased by where the series happened to
# start. Also covers the 100-bar rolling volatility/volume windows.
WARMUP_BARS = 250

FEATURE_NAMES = [
    "logret_1_z",      # 1-bar log return / rolling volatility
    "logret_8_z",      # 8-bar log return / rolling volatility
    "logret_32_z",     # 32-bar log return / rolling volatility
    "close_vs_ema20",  # close/EMA20 - 1, scaled
    "close_vs_ema50",  # close/EMA50 - 1, scaled
    "ema20_vs_ema50",  # EMA20/EMA50 - 1, scaled (trend)
    "rsi14",           # (RSI14 - 50) / 50
    "volatility_ratio",  # log(vol20 / vol100), scaled
    "range_pct",       # (high - low) / close, scaled
    "volume_z",        # log-volume z-score vs rolling window
]


def _clip(x: pd.Series, lo: float = -3.0, hi: float = 3.0) -> pd.Series:
    return x.clip(lo, hi) / hi


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def compute_features(df: pd.DataFrame) -> np.ndarray:
    """Return float32 array (n_bars, len(FEATURE_NAMES)), causal per row.

    Rows before WARMUP_BARS contain partial-window values and are zeroed;
    the env never starts an episode inside the warm-up.
    """
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    logret = np.log(close / close.shift(1))
    vol = logret.rolling(100).std().replace(0, np.nan)
    vol20 = logret.rolling(20).std()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    log_vol = np.log1p(volume)
    vol_mean = log_vol.rolling(100).mean()
    vol_std = log_vol.rolling(100).std().replace(0, np.nan)

    feats = pd.DataFrame({
        "logret_1_z": _clip(logret / vol),
        "logret_8_z": _clip(np.log(close / close.shift(8)) / (vol * np.sqrt(8))),
        "logret_32_z": _clip(np.log(close / close.shift(32)) / (vol * np.sqrt(32))),
        # EMA distances in units of the move expected over the EMA span
        # (vol * sqrt(span)): interval-independent, unlike fixed
        # multipliers that saturate on slow intervals.
        "close_vs_ema20": _clip((close / ema20 - 1) / (vol * np.sqrt(20))),
        "close_vs_ema50": _clip((close / ema50 - 1) / (vol * np.sqrt(50))),
        "ema20_vs_ema50": _clip((ema20 / ema50 - 1) / (vol * np.sqrt(50))),
        "rsi14": ((_rsi(close) - 50) / 50).clip(-1, 1),
        # Short vs long volatility: >0 means the market just got wilder
        # than its own recent norm, on any interval.
        "volatility_ratio": _clip(np.log(vol20 / vol)),
        # Bar range in units of typical bar volatility.
        "range_pct": _clip(((high - low) / close) / vol, 0, 3),
        "volume_z": _clip((log_vol - vol_mean) / vol_std),
    })[FEATURE_NAMES]

    out = feats.fillna(0.0).to_numpy(dtype=np.float32).copy()
    out[:WARMUP_BARS] = 0.0
    return np.clip(out, -1.0, 1.0)
