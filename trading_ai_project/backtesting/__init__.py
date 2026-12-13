"""Honest backtesting + Monte Carlo for the AI Trading Project.

Kept dependency-light (numpy/pandas only) so it runs without TA-Lib,
PyTorch or Stable-Baselines3.
"""
from .data import download_klines, parse_klines_csv, validate_ohlcv
from .engine import BacktestResult, buy_and_hold, ema_crossover_signal, run_backtest
from .metrics import format_summary, max_drawdown, summarise
from .montecarlo import MonteCarloResult, block_bootstrap, format_monte_carlo
from .walkforward import (
    Fold, WalkForwardResult, format_walk_forward, walk_forward,
)

__all__ = [
    "BacktestResult", "Fold", "MonteCarloResult", "WalkForwardResult",
    "block_bootstrap", "buy_and_hold", "download_klines",
    "ema_crossover_signal", "format_monte_carlo", "format_summary",
    "format_walk_forward", "max_drawdown", "parse_klines_csv", "run_backtest",
    "summarise", "validate_ohlcv", "walk_forward",
]
