"""Event-driven long/flat backtest with no lookahead bias.

Rules that keep the result honest:
- The signal for bar t uses only data up to and including bar t's close.
- Orders execute at bar t+1's *open*, never at the price that produced
  the signal.
- Every fill pays a fee and adverse slippage (both in basis points).
- Equity is marked to market at each bar's close.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    quantity: float = 0.0
    fees_paid: float = 0.0

    @property
    def pnl(self) -> float | None:
        if self.exit_price is None:
            return None
        return self.quantity * (self.exit_price - self.entry_price) - self.fees_paid

    @property
    def return_pct(self) -> float | None:
        if self.exit_price is None:
            return None
        cost = self.quantity * self.entry_price
        return self.pnl / cost if cost else None


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: list[Trade] = field(default_factory=list)
    initial_balance: float = 10_000.0

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1])

    @property
    def closed_trades(self) -> list[Trade]:
        return [t for t in self.trades if t.exit_price is not None]


# With ewm(adjust=False) the seed price still carries weight
# (1 - 2/(span+1))**n after n bars: ~e**-2 = 13.5% after `span` bars,
# which biases early signals toward wherever the series happened to
# start. After 3*span bars the seed weight is ~e**-6 = 0.25%
# (negligible), so signals are only trusted after that much history.
# (Brief C1 lowered this from 5: with 5*slow, slow candidates stayed
# flat for whole early walk-forward train windows and could win with
# a Sharpe of 0 by definition. 3*slow plus pre-2020 warm-up history
# and an eligibility rule fix that without seed bias returning.)
EMA_WARMUP_MULTIPLIER = 3


def ema_warmup_bars(span: int) -> int:
    """Bars of history needed before an EMA(span) signal is unbiased."""
    return EMA_WARMUP_MULTIPLIER * span


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def ema_crossover_signal(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.Series:
    """1 = want to be long, 0 = flat. Signal at t uses closes up to t only."""
    if fast >= slow:
        raise ValueError("fast EMA span must be smaller than slow EMA span")
    signal = (ema(df["close"], fast) > ema(df["close"], slow)).astype(int)
    # Warm-up: stay flat until the slow EMA has seen 3*slow bars, so the
    # seed price no longer biases the signal (see EMA_WARMUP_MULTIPLIER).
    # Callers that have earlier history should prepend it (walk-forward
    # and evaluate_ppo do) so this does not eat into the judged window.
    warmup = ema_warmup_bars(slow)
    signal.iloc[:warmup] = 0
    return signal


def run_backtest(df: pd.DataFrame, signal: pd.Series,
                 initial_balance: float = 10_000.0,
                 fee_bps: float = 10.0, slippage_bps: float = 5.0) -> BacktestResult:
    """All-in long/flat backtest. `signal[t]` is acted on at open of t+1.

    Vectorised with numpy (brief B6): position changes only happen at
    signal transitions, so equity is filled per holding segment instead
    of looping over every bar with .iloc. The fill logic is unchanged --
    entry/exit at the transition bar's open with adverse slippage, fee
    on every fill, mark-to-market at each close, and any position still
    open at the end is closed at the final close paying exit costs.
    tests/test_vectorised_backtest.py proves bar-for-bar identical
    results against the original per-bar implementation.
    """
    fee_rate, slip_rate = fee_bps / 10_000, slippage_bps / 10_000
    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    timestamps = df["timestamp"].tolist()
    equity = np.full(n, float(initial_balance))
    trades: list[Trade] = []
    if n == 0 or initial_balance <= 0:
        return BacktestResult(
            equity=pd.Series(equity, index=df["timestamp"], name="equity"),
            trades=trades, initial_balance=initial_balance)

    # want_long[t]: position held during bar t, decided by signal[t-1]
    # (acted on at bar t's open). Bar 0 can never hold a position.
    want_long = np.zeros(n, dtype=bool)
    if n > 1:
        want_long[1:] = np.asarray(signal)[:n - 1] == 1
    prev_long = np.zeros(n, dtype=bool)
    prev_long[1:] = want_long[:-1]
    entries = np.flatnonzero(want_long & ~prev_long)
    exits = np.flatnonzero(~want_long & prev_long)

    cash = float(initial_balance)
    flat_from = 0  # equity[flat_from:entry] sits in cash
    for i, entry in enumerate(entries):
        equity[flat_from:entry] = cash
        fill = opens[entry] * (1 + slip_rate)
        qty = cash / (fill * (1 + fee_rate))
        fee = qty * fill * fee_rate
        trade = Trade(timestamps[entry], fill, quantity=qty, fees_paid=fee)
        trades.append(trade)
        exit_idx = exits[i] if i < len(exits) else None
        if exit_idx is None:
            # Still open at the end: mark to market, then close at the
            # final close paying exit costs so PnL is complete.
            equity[entry:] = qty * closes[entry:]
            fill = closes[-1] * (1 - slip_rate)
            fee = qty * fill * fee_rate
            trade.exit_time = timestamps[-1]
            trade.exit_price = fill
            trade.fees_paid += fee
            equity[-1] = qty * fill - fee
            flat_from = n
        else:
            equity[entry:exit_idx] = qty * closes[entry:exit_idx]
            fill = opens[exit_idx] * (1 - slip_rate)
            fee = qty * fill * fee_rate
            cash = qty * fill - fee
            trade.exit_time = timestamps[exit_idx]
            trade.exit_price = fill
            trade.fees_paid += fee
            flat_from = exit_idx
    equity[flat_from:] = cash if trades and flat_from < n else equity[flat_from:]

    return BacktestResult(
        equity=pd.Series(equity, index=df["timestamp"], name="equity"),
        trades=trades, initial_balance=initial_balance,
    )


def buy_and_hold(df: pd.DataFrame, initial_balance: float = 10_000.0,
                 fee_bps: float = 10.0, slippage_bps: float = 5.0) -> BacktestResult:
    """Benchmark: buy at first open (with costs), hold, sell at final close."""
    signal = pd.Series(1, index=df.index)
    signal.iloc[0] = 1
    # Force entry on bar 1 open by pretending bar 0 already signalled long;
    # run_backtest acts on signal[t-1], so this buys at df.open[1]. To keep
    # the benchmark comparable we accept that one-bar offset and document it.
    return run_backtest(df, signal, initial_balance, fee_bps, slippage_bps)
