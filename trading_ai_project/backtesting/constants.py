"""Shared constants for backtesting and RL evaluation.

One definition of periods-per-year so Sharpe/CAGR annualisation can
never silently differ between the backtest scripts and the PPO
evaluation (brief B5). Crypto trades every day, hence 365.
"""

PERIODS_PER_YEAR = {
    "1m": 365 * 24 * 60,
    "5m": 365 * 24 * 12,
    "15m": 365 * 24 * 4,
    "30m": 365 * 24 * 2,
    "1h": 365 * 24,
    "4h": 365 * 6,
    "1d": 365,
}
