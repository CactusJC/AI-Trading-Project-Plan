"""Honest backtesting + Monte Carlo for the AI Trading Project.

Kept dependency-light (numpy/pandas only) so it runs without TA-Lib,
PyTorch or Stable-Baselines3.
"""
from .constants import PERIODS_PER_YEAR
from .data import (
    DEV_END,
    DEV_START,
    HOLDOUT_START,
    append_holdout_log,
    download_klines,
    last_complete_month_end,
    parse_klines_csv,
    resolve_data_end,
    validate_ohlcv,
)
from .engine import (
    BacktestResult,
    buy_and_hold,
    ema_crossover_signal,
    ema_warmup_bars,
    run_backtest,
)
from .metrics import format_summary, max_drawdown, summarise
from .montecarlo import MonteCarloResult, block_bootstrap, format_monte_carlo
from .walkforward import (
    Fold,
    WalkForwardResult,
    format_walk_forward,
    holdout_log_metrics,
    holdout_slice_returns,
    holdout_slice_summary,
    monte_carlo_holdout,
    monte_carlo_oos,
    oos_returns,
    walk_forward,
)

__all__ = [
    "DEV_END", "DEV_START", "HOLDOUT_START", "PERIODS_PER_YEAR",
    "BacktestResult", "Fold", "MonteCarloResult", "WalkForwardResult",
    "append_holdout_log", "block_bootstrap", "buy_and_hold",
    "download_klines", "last_complete_month_end", "resolve_data_end",
    "ema_crossover_signal", "ema_warmup_bars", "format_monte_carlo", "format_summary",
    "monte_carlo_oos", "oos_returns",
    "format_walk_forward", "holdout_log_metrics", "holdout_slice_returns",
    "holdout_slice_summary", "monte_carlo_holdout", "max_drawdown", "parse_klines_csv", "run_backtest",
    "summarise", "validate_ohlcv", "walk_forward",
]
