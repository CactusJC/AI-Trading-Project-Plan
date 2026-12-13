"""Reproducible, key-free market data from Binance public archives.

Source: https://data.binance.vision (Binance's official public data archive).
Monthly spot kline ZIPs need no API key, no account and no live-trading
credentials, and a given month file never changes, which makes backtests
reproducible. Files are cached on disk so repeat runs work offline.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import warnings
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"

# Holdout discipline (brief A1): development data ends 2025-12-31. Anything
# from 2026-01-01 on is a fresh holdout that may only be loaded through an
# explicit --holdout flag, and every such run is logged. The 2025 test slice
# has already been looked at, so it no longer counts as a clean test.
DEV_START = date(2020, 1, 1)
DEV_END = date(2025, 12, 31)
HOLDOUT_START = date(2026, 1, 1)
HOLDOUT_LOG = Path("runs/holdout_log.jsonl")


def last_complete_month_end(today: date | None = None) -> date:
    """Last day of the most recent fully published month.

    Binance monthly archives for a month appear after that month ends, so
    the safe default end is the end of last month, never a partial month.
    """
    today = today or date.today()
    return today.replace(day=1) - timedelta(days=1)


def resolve_data_end(end: date | None, holdout: bool = False,
                     today: date | None = None) -> tuple[date, bool]:
    """Resolve a requested end date under holdout discipline.

    Returns (end, clamped). Without ``holdout`` the end is clamped to
    DEV_END so holdout bars can never leak into a dev run through a
    default or an over-eager --end. With ``holdout`` the default end is
    the last complete month.
    """
    if holdout:
        resolved = end or last_complete_month_end(today)
        if resolved < HOLDOUT_START:
            raise ValueError(
                f"holdout end {resolved} is before holdout start "
                f"{HOLDOUT_START}; nothing to evaluate")
        return resolved, False
    resolved = end or DEV_END
    if resolved > DEV_END:
        return DEV_END, True
    return resolved, False


def append_holdout_log(entry: dict, path: str | Path = HOLDOUT_LOG) -> Path:
    """Append one holdout run to the JSONL log so peeking stays visible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    return path
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


# Largest tolerated share of missing bars on intraday data (brief A7).
# Above this, gaps would silently distort returns/Sharpe, so loading
# fails loudly instead of producing quietly wrong numbers.
MAX_MISSING_FRACTION_INTRADAY = 0.001  # 0.1%

INTERVAL_FREQ = {"1d": "1D", "4h": "4h", "1h": "1h", "30m": "30min",
                 "15m": "15min", "5m": "5min", "1m": "1min"}


@dataclass
class DataQuality:
    rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    duplicates_removed: int
    missing_bars: int
    expected_bars: int = 0
    # (gap_start, gap_end, missing_bars) for the largest gaps, biggest first.
    largest_gaps: tuple = ()

    @property
    def missing_fraction(self) -> float:
        return self.missing_bars / self.expected_bars if self.expected_bars else 0.0

    @property
    def missing_pct(self) -> float:
        return self.missing_fraction * 100

    def gap_report(self) -> str:
        """Human-readable largest gaps, '' when the data is complete.

        Accepted gaps (below the intraday limit, or daily) still matter:
        the backtest treats the bars around a gap as consecutive, so
        where the holes are must be visible in every run's output.
        """
        if not self.largest_gaps:
            return ""
        return ("largest gaps: " + ", ".join(
            f"{a}..{b} ({n} bars)" for a, b, n in self.largest_gaps))


def parse_klines_csv(raw: bytes) -> pd.DataFrame:
    """Parse one Binance kline CSV (with or without header) into OHLCV."""
    text = raw.decode("utf-8")
    first = text.lstrip().splitlines()[0]
    has_header = first.lower().startswith("open_time")
    df = pd.read_csv(
        io.StringIO(text),
        header=0 if has_header else None,
        names=None if has_header else COLUMNS,
    )
    df.columns = [str(c).strip().lower() for c in df.columns]
    # Binance switched open_time from milliseconds to microseconds in 2025
    # archives; normalise by magnitude.
    ts = pd.to_numeric(df["open_time"])
    unit = "us" if ts.iloc[0] > 10**14 else "ms"
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(ts, unit=unit, utc=True),
        "open": pd.to_numeric(df["open"]),
        "high": pd.to_numeric(df["high"]),
        "low": pd.to_numeric(df["low"]),
        "close": pd.to_numeric(df["close"]),
        "volume": pd.to_numeric(df["volume"]),
    })
    return out


def validate_ohlcv(df: pd.DataFrame, interval: str = "1d",
                   max_missing_fraction: float = MAX_MISSING_FRACTION_INTRADAY,
                   ) -> tuple[pd.DataFrame, DataQuality]:
    """Sort, de-duplicate and sanity-check OHLCV data. Raises on bad data.

    Missing bars are counted against the full expected grid between the
    first and last bar, and the largest gaps are reported in the returned
    DataQuality. Intraday data with more than ``max_missing_fraction``
    (default 0.1%) missing bars is rejected: silently bridging gaps
    would distort per-bar returns. Daily data only warns, since a few
    missing days in early archives should not block a backtest outright.
    """
    if df.empty:
        raise ValueError("empty dataset")
    before = len(df)
    df = (df.sort_values("timestamp")
            .drop_duplicates("timestamp", keep="first")
            .reset_index(drop=True))
    # NaN/inf would slip past the comparisons below (they evaluate False),
    # so reject non-finite prices explicitly first.
    if not np.isfinite(df[["open", "high", "low", "close"]].to_numpy(dtype=float)).all():
        raise ValueError("non-finite prices in dataset")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("non-positive prices in dataset")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("high below open/close/low in dataset")
    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("low above open/close/high in dataset")
    freq = INTERVAL_FREQ.get(interval)
    missing = 0
    expected_bars = len(df)
    largest_gaps: tuple = ()
    if freq:
        expected = pd.date_range(df["timestamp"].iloc[0], df["timestamp"].iloc[-1],
                                 freq=freq, tz="UTC")
        expected_bars = len(expected)
        missing = int(expected_bars - len(df))
        if missing:
            step = expected[1] - expected[0] if expected_bars > 1 else None
            gaps = []
            stamps = df["timestamp"]
            for prev, nxt in zip(stamps.iloc[:-1], stamps.iloc[1:]):
                gap_bars = int(round((nxt - prev) / step)) - 1 if step else 0
                if gap_bars > 0:
                    gaps.append((prev + step, nxt - step, gap_bars))
            largest_gaps = tuple(sorted(gaps, key=lambda g: -g[2])[:5])
    quality = DataQuality(
        rows=len(df), start=df["timestamp"].iloc[0], end=df["timestamp"].iloc[-1],
        duplicates_removed=before - len(df), missing_bars=missing,
        expected_bars=expected_bars, largest_gaps=largest_gaps,
    )
    if missing and quality.missing_fraction > max_missing_fraction:
        detail = (f"{missing} of {expected_bars} bars missing "
                  f"({quality.missing_pct:.3f}% > "
                  f"{max_missing_fraction * 100:.3f}% limit); largest gaps: "
                  + ", ".join(f"{a}..{b} ({n} bars)"
                              for a, b, n in largest_gaps))
        if interval == "1d":
            warnings.warn(f"daily data has gaps: {detail}", stacklevel=2)
        else:
            raise ValueError(f"too many missing {interval} bars: {detail}")
    return df, quality


def _fetch_bytes(url: str, retries: int = 3, backoff: float = 1.0,
                 opener=None, sleep=time.sleep) -> bytes:
    """GET ``url`` with exponential-backoff retries on transient errors.

    Retries HTTP 429/5xx and connection errors; other HTTP errors
    (notably 404 for an unpublished month) raise immediately.
    """
    opener = opener or urlopen
    for attempt in range(retries + 1):
        try:
            with opener(url, timeout=60) as resp:  # noqa: S310 - fixed Binance host
                return resp.read()
        except HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            last = exc
        except (URLError, TimeoutError, OSError) as exc:
            last = exc
        if attempt == retries:
            raise last
        sleep(backoff * 2 ** attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def _verify_checksum(name: str, payload: bytes, checksum_text: str) -> None:
    """Verify ``payload`` against a Binance .CHECKSUM file's SHA256."""
    expected = checksum_text.split()[0].strip().lower() if checksum_text.split() else ""
    actual = hashlib.sha256(payload).hexdigest()
    if not expected or actual != expected:
        raise ValueError(
            f"SHA256 checksum mismatch for {name}: expected {expected or '?'}, "
            f"got {actual}; refusing to cache/use a corrupt download")


def _months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def download_klines(symbol: str = "BTCUSDT", interval: str = "1d",
                    start: date = DEV_START, end: date | None = None,
                    cache_dir: str | Path = "data/cache",
                    holdout: bool = False) -> tuple[pd.DataFrame, DataQuality]:
    """Download (or load from cache) monthly klines and return validated OHLCV.

    ``end=None`` means the last complete month, clamped to DEV_END unless
    ``holdout=True`` — holdout data is unreachable by default. A month that
    Binance has not published yet (HTTP 404) is skipped with a warning and
    the data simply ends at the last available complete month.
    """
    end, clamped = resolve_data_end(end, holdout=holdout)
    if clamped:
        print(f"WARNING: end clamped to {DEV_END} (dev data); pass "
              f"--holdout to load {HOLDOUT_START}+ data explicitly.")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for year, month in _months(start, end):
        name = f"{symbol}-{interval}-{year}-{month:02d}.zip"
        path = cache / name
        checksum_path = cache / f"{name}.CHECKSUM"
        if path.exists() and checksum_path.exists():
            # Offline integrity check of the cached file against the
            # checksum saved when it was downloaded.
            _verify_checksum(name, path.read_bytes(),
                             checksum_path.read_text(encoding="utf-8"))
        if not path.exists():
            url = f"{BASE_URL}/{symbol}/{interval}/{name}"
            try:
                payload = _fetch_bytes(url)
            except HTTPError as exc:
                if exc.code == 404:
                    print(f"WARNING: {name} not published yet (404); "
                          f"ending data at the last available month.")
                    continue
                raise
            # Verify against Binance's published SHA256 when available
            # before anything is cached; a mismatch aborts the load.
            try:
                checksum_text = _fetch_bytes(f"{url}.CHECKSUM").decode("utf-8")
            except (HTTPError, URLError, OSError, UnicodeDecodeError) as exc:
                print(f"WARNING: no checksum available for {name} "
                      f"({exc}); using download unverified.")
            else:
                _verify_checksum(name, payload, checksum_text)
                checksum_path.write_text(checksum_text, encoding="utf-8")
            path.write_bytes(payload)
        with zipfile.ZipFile(path) as zf:
            csv_name = zf.namelist()[0]
            frames.append(parse_klines_csv(zf.read(csv_name)))
    if not frames:
        raise ValueError(
            f"no kline data available for {symbol} {interval} "
            f"{start}..{end} (all months missing/unpublished)")
    df = pd.concat(frames, ignore_index=True)
    # Upper bound exclusive: end is inclusive as a date, so keep bars
    # strictly before midnight after end (not the next day's first bar).
    mask = (df["timestamp"] >= pd.Timestamp(start, tz="UTC")) & \
           (df["timestamp"] < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))
    return validate_ohlcv(df[mask], interval)
