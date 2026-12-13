# Legacy code (unused)

This directory holds the original project code, kept for reference only.
Nothing in the current code (`trading_ai_project/backtesting/`,
`trading_ai_project/rl/`, `train_ppo.py`, `evaluate_ppo.py`,
`evaluate_seeds.py`, `backtest_montecarlo.py`, `walkforward.py`, `tests/`)
imports anything from here; that was verified before the move.

Contents: the old Gym environment (`trading_ai_project/env/gym_env.py`,
unnormalised observations, raw-currency reward, negligible slippage,
TA-Lib dependency), the original train/evaluate/backtest scripts, the
LN Markets client, Pine script parser, SQLite helpers, the old bundled
dataset, and assorted one-off scripts. Dependencies for this code are in
`../requirements-legacy.txt` (old CUDA pins, pyodbc, ln-markets).

Do not build on this code; use the backtesting toolkit and the PPO
pipeline in the repository root instead. No live trading, no API keys,
no order code.
