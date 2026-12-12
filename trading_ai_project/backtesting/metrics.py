"""Performance metrics for a backtest equity curve."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline as a positive fraction (0.5 = -50%)."""
    peak = equity.cummax()
    return float(((peak - equity) / peak).max())


def summarise(result: BacktestResult, periods_per_year: int = 365) -> dict:
    equity = result.equity
    returns = equity.pct_change().dropna()
    years = max(len(equity) / periods_per_year, 1e-9)
    total_return = result.final_equity / result.initial_balance - 1
    sharpe = (returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year)
              if returns.std(ddof=1) > 0 else 0.0)
    closed = result.closed_trades
    wins = sum(1 for t in closed if (t.pnl or 0) > 0)
    return {
        "initial_balance": result.initial_balance,
        "final_equity": result.final_equity,
        "total_return_pct": total_return * 100,
        "cagr_pct": ((1 + total_return) ** (1 / years) - 1) * 100,
        "sharpe": float(sharpe),
        "max_drawdown_pct": max_drawdown(equity) * 100,
        "num_trades": len(closed),
        "win_rate_pct": (wins / len(closed) * 100) if closed else 0.0,
    }


def format_summary(name: str, m: dict) -> str:
    return (
        f"{name}:\n"
        f"  final equity   : {m['final_equity']:,.2f} "
        f"(from {m['initial_balance']:,.2f})\n"
        f"  total return   : {m['total_return_pct']:+.2f}%\n"
        f"  CAGR           : {m['cagr_pct']:+.2f}%\n"
        f"  Sharpe         : {m['sharpe']:.2f}\n"
        f"  max drawdown   : -{m['max_drawdown_pct']:.2f}%\n"
        f"  trades         : {m['num_trades']}  win rate: {m['win_rate_pct']:.1f}%"
    )
