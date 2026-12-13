"""Shared helpers for PPO training/evaluation scripts."""
from __future__ import annotations

from datetime import date

import pandas as pd

from ..backtesting.data import download_klines

# 15m is the default: 2020-2025 is ~210k bars — plenty of experience
# without the noise and fee-drag of 1m (~3.15M bars, where a 15 bps
# round trip needs a >0.15% move just to break even, far above the
# typical 1-minute move). 5m (~630k bars) and 1h (~52k) also work;
# 1m is allowed but warned about.
INTERVALS = ("1m", "5m", "15m", "1h", "4h", "1d")
PERIODS_PER_YEAR = {
    "1m": 365 * 24 * 60, "5m": 365 * 24 * 12, "15m": 365 * 24 * 4,
    "1h": 365 * 24, "4h": 365 * 6, "1d": 365,
}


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
          f"missing bars: {quality.missing_bars}")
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
