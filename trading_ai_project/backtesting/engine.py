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
# start. After 5*span bars the seed weight is ~e**-10 (negligible), so
# signals are only trusted after that much history.
EMA_WARMUP_MULTIPLIER = 5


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
    # Warm-up: stay flat until the slow EMA has seen 5*slow bars, so the
    # seed price no longer biases the signal (see EMA_WARMUP_MULTIPLIER).
    # Callers that have earlier history should prepend it (walk-forward
    # and evaluate_ppo do) so this does not eat into the judged window.
    warmup = ema_warmup_bars(slow)
    signal.iloc[:warmup] = 0
    return signal


def run_backtest(df: pd.DataFrame, signal: pd.Series,
                 initial_balance: float = 10_000.0,
                 fee_bps: float = 10.0, slippage_bps: float = 5.0) -> BacktestResult:
    """All-in long/flat backtest. `signal[t]` is acted on at open of t+1."""
    fee_rate, slip_rate = fee_bps / 10_000, slippage_bps / 10_000
    cash, qty = initial_balance, 0.0
    trades: list[Trade] = []
    open_trade: Trade | None = None
    equity = np.empty(len(df))

    for t in range(len(df)):
        if t > 0:
            want_long = int(signal.iloc[t - 1]) == 1
            open_price = float(df["open"].iloc[t])
            if want_long and qty == 0 and cash > 0:
                fill = open_price * (1 + slip_rate)
                qty = cash / (fill * (1 + fee_rate))
                fee = qty * fill * fee_rate
                cash = 0.0
                open_trade = Trade(df["timestamp"].iloc[t], fill,
                                   quantity=qty, fees_paid=fee)
                trades.append(open_trade)
            elif not want_long and qty > 0:
                fill = open_price * (1 - slip_rate)
                fee = qty * fill * fee_rate
                cash = qty * fill - fee
                if open_trade is not None:
                    open_trade.exit_time = df["timestamp"].iloc[t]
                    open_trade.exit_price = fill
                    open_trade.fees_paid += fee
                    open_trade = None
                qty = 0.0
        equity[t] = cash + qty * float(df["close"].iloc[t])

    # Close any open position at the final close so PnL/win-rate are complete.
    if open_trade is not None and qty > 0:
        fill = float(df["close"].iloc[-1]) * (1 - slip_rate)
        fee = qty * fill * fee_rate
        open_trade.exit_time = df["timestamp"].iloc[-1]
        open_trade.exit_price = fill
        open_trade.fees_paid += fee
        equity[-1] = qty * fill - fee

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
