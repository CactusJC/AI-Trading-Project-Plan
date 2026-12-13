"""Shared helpers for PPO training/evaluation scripts."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from ..backtesting.constants import PERIODS_PER_YEAR
from ..backtesting.data import download_klines
from .features import FEATURE_VERSION

# 15m is the default: 2020-2025 is ~210k bars — plenty of experience
# without the noise and fee-drag of 1m (~3.15M bars, where a 15 bps
# round trip needs a >0.15% move just to break even, far above the
# typical 1-minute move). 5m (~630k bars) and 1h (~52k) also work;
# 1m is allowed but warned about.
__all__ = ["INTERVALS", "PERIODS_PER_YEAR", "load_data",
           "split_time_series", "model_config_path", "check_feature_version"]

INTERVALS = ("1m", "5m", "15m", "1h", "4h", "1d")
# PERIODS_PER_YEAR is the shared backtesting constant (brief B5),
# re-exported here for the PPO scripts.


def load_data(symbol: str, interval: str, start: str,
              end: str | None = None, cache_dir: str = "data/cache",
              holdout: bool = False) -> pd.DataFrame:
    """Load klines under holdout discipline (see backtesting.data).

    Without ``holdout=True`` the end is clamped to 2025-12-31, so training
    and dev evaluation can never touch 2026+ bars.
    """
    if interval == "1m":
        print("WARNING: 1m data is mostly noise and fees/slippage will "
              "eat almost any edge; training will also be very slow. "
              "Consider 5m or 15m.")
    df, quality = download_klines(
        symbol, interval, date.fromisoformat(start),
        date.fromisoformat(end) if end else None,
        cache_dir=cache_dir, holdout=holdout)
    print(f"Data: {symbol} {interval}, {quality.rows} bars, "
          f"{quality.start.date()} .. {quality.end.date()}, "
          f"missing bars: {quality.missing_bars} "
          f"({quality.missing_pct:.3f}%)")
    if quality.gap_report():
        print(f"  {quality.gap_report()}")
    return df


def split_time_series(df: pd.DataFrame, train_frac: float = 0.70,
                      val_frac: float = 0.15
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict chronological train/validation/test split (never shuffled).

    The test slice is the most recent data and must stay untouched until
    final evaluation; model selection happens on validation only.
    """
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 - train_frac:
        raise ValueError("invalid split fractions")
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train = df.iloc[:i_train].reset_index(drop=True)
    val = df.iloc[i_train:i_val].reset_index(drop=True)
    test = df.iloc[i_val:].reset_index(drop=True)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        if len(part) < 500:
            raise ValueError(
                f"{name} split has only {len(part)} bars; use a longer "
                "date range or a smaller interval")
        print(f"{name:>10}: {len(part):>7} bars  "
              f"{part['timestamp'].iloc[0].date()} .. "
              f"{part['timestamp'].iloc[-1].date()}")
    return train, val, test


def model_config_path(model_path: str | Path) -> Path:
    """config.json train_ppo.py wrote next to a model.

    Layout: <out>/seed_N/config.json, model at seed_N/best/best_model.zip
    or seed_N/final_model.zip. Walk up from the model file until a
    config.json is found (at most two levels).
    """
    path = Path(model_path)
    for parent in (path.parent, path.parent.parent):
        candidate = parent / "config.json"
        if candidate.is_file():
            return candidate
    return path.parent / "config.json"


def check_feature_version(model_path: str | Path) -> None:
    """Refuse to evaluate a model trained on other feature scaling.

    Observations changed meaning in FEATURE_VERSION 2 (A6: volatility-
    relative scaling); feeding v2 features to a v1 policy (or vice versa)
    silently produces garbage. Models without a recorded version predate
    the constant and count as version 1.
    """
    config_path = model_config_path(model_path)
    version = 1
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
            version = int(config.get("feature_version", 1))
        except (ValueError, TypeError, json.JSONDecodeError):
            version = 1
    if version != FEATURE_VERSION:
        raise ValueError(
            f"{model_path} was trained with feature version {version}, "
            f"but this code computes version {FEATURE_VERSION} features; "
            "evaluating it would feed the policy observations with a "
            "different meaning. Retrain with the current code.")
