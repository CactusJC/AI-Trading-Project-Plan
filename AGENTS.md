# AGENTS.md — guidance for AI coding agents

Repo: github.com/CactusJC/AI-Trading-Project-Plan
Default branch: `feature-ai-trading-bot` (there is no `main`). PR #18 (eval
frequency, truncation, tensorboard, Docker PUID/PGID) is merged.

## Project in one paragraph
BTC research: an honest backtesting toolkit (`trading_ai_project/backtesting/`:
data from Binance public archive, long/flat engine, metrics, block-bootstrap
Monte Carlo, EMA walk-forward) and a PPO agent (`trading_ai_project/rl/`,
`train_ppo.py`, `evaluate_ppo.py`, SB3 + Gymnasium, CPU/Docker on Unraid).
Legacy code (old gym_env, TA-Lib, LN Markets client) is kept but unused.

## How to run
- Tests (offline, no torch needed): `pip install -r requirements-backtest.txt gymnasium`
  then `python -m pytest tests/ -q`
- Backtest / walk-forward: `python backtest_montecarlo.py`, `python walkforward.py`
- PPO: `pip install -r requirements-rl.txt`, `python train_ppo.py`,
  `python evaluate_ppo.py --model runs/ppo/seed_0/best/best_model.zip`
- Docker (Unraid): `docker compose build`, then
  `PUID=99 PGID=100 docker compose run --rm train`

## Invariants — never break these
- No lookahead: signal at bar t uses data <= close t; fills at open t+1.
- Every fill pays fee + slippage (default 10 + 5 bps); baselines get identical costs.
- Splits are strictly chronological; never shuffle time series.
- No live trading, no API keys, no order code anywhere.
- Tests run offline (synthetic data, no network, no torch for env tests).
- README results are only changed after a real rerun; put the exact command next to the numbers.
- One PR per task, branched from `feature-ai-trading-bot`, with tests; never push to the default branch.

## A. Methodology (priority order)

A1. Fresh holdout (2026)
- Dev data stays 2020-01-01..2025-12-31 (the 2025 test slice has already been
  looked at, so it is no longer a clean test).
- Add a final holdout from 2026-01-01 to the last complete month. Make the
  data end default "last complete month" and handle a 404 for an unpublished
  month gracefully.
- Add an explicit `--holdout` flag to evaluate_ppo.py and walkforward.py. Without
  it the holdout is never loaded. Append every holdout run (timestamp, model,
  args, metrics) to `runs/holdout_log.jsonl` so peeking is visible.
- Accept: holdout is unreachable by default; test proves dev/holdout don't overlap.

A2. EMA warm-up too short (walk-forward)
- With `ewm(adjust=False)`, after exactly `slow` bars the first price still has
  (1-2/(s+1))^s ≈ e^-2 ≈ 13.5% weight, for any span. Signals at the start of
  every train and test window are biased.
- Fix: warm up on up to 5×slow bars of prior history (weight ≈ e^-10), in both
  `_evaluate_test_window` and train-window parameter selection. Prior bars feed
  the indicator only and never count in metrics/trades.
- Accept: test that the signal at test start matches the signal computed on the
  full history; existing no-lookahead/fold-boundary tests still pass.

A3. Monte Carlo on out-of-sample returns
- backtest_montecarlo.py bootstraps in-sample returns from a bull market, so
  "P(loss) 2.4%" is optimistic. Add MC on the chained walk-forward OOS returns
  (`walkforward.py --mc`). Label the in-sample MC output as in-sample.
- Use a circular or stationary bootstrap: block starts are now uniform on
  [0, n-block], so the last bars are underrepresented.

A4. Multi-seed evaluation
- New `evaluate_seeds.py`: run every `runs/ppo/seed_*/best/best_model.zip` on the
  same test slice with the existing aligned baselines.
- Output a per-seed table, median and IQR of return/Sharpe/max DD, and the count of
  seeds beating EMA 20/50 and buy-and-hold. Verdict is "no edge" unless a clear
  majority beats EMA 20/50.

A5. Evaluation fairness
- `run_policy` ends with an open position and pays no exit cost; `run_backtest`
  baselines do. Charge the exit cost at the end of evaluation (reporting only,
  not in training reward).

A6. Interval-dependent feature scaling (rl/features.py)
- `volatility_20` divides by a fixed 0.005 and saturates at 1.0 on 1d (and
  partly 4h); `close_vs_ema*` use fixed multipliers. Normalise by rolling
  volatility instead (e.g. vol20/vol100, (close/ema-1)/vol).
- This changes observations: add `FEATURE_VERSION`, save it in config.json, and
  refuse to evaluate a model trained on a different version.

A7. Smaller items — done in #26, except optional PPO walk-forward retraining: skipped, it needs torch/SB3 in the loop and cannot be tested offline without them; the fixed 70/15/15 split plus multi-seed evaluation stays the PPO protocol for now.
- Walk-forward closes every position at each fold end and reopens it next fold,
  which costs an extra round trip. Either carry positions across folds or
  document the cost.
- Data: `missing_bars` is counted but not acted on. Report the largest gaps; fail
  above a threshold (e.g. >0.1% missing) for intraday data.
- Downloads: verify Binance `.CHECKSUM` files; retry with backoff.
- Report the number of configurations tried next to the best result (grid of 16
  EMA pairs, number of PPO seeds/checkpoints) to make multiple testing visible.
- Optional, heavy: rolling walk-forward retraining for PPO instead of one 70/15/15 split.

## B. Repo hygiene

B1. Remove these from tracking with `git rm --cached` (already in .gitignore):
    ta-lib-0.4.0-src.tar.gz, ta-lib-0.4.0-src.tar.gz.1, ta-lib/config.status,
    trading_ai_project.egg-info/, trading_ai_project/database/trading_data.db,
    trading_ai_project/performance.png, trading_ai_project/models/ppo_trading_agent.zip
B2. Move legacy code to `legacy/` (gym_env.py, train_agent.py, evaluate_agent.py,
    backtest.py, root test_*.py, main.py, config.yaml, utils/, api/, pine_scripts/,
    database/, install.sh, verify_install.py, inspect_client.py, etc.) after
    checking nothing in the new code imports it. Rename requirements.txt
    (CUDA pins, pyodbc, ln-markets) to requirements-legacy.txt.
B3. Replace setup.py with pyproject.toml; scripts must not depend on the cwd. — done in this PR (branch b3-b5-b6-hygiene, stacked on #26)
B4. GitHub Actions: pytest with requirements-backtest.txt + gymnasium (no torch),
    plus ruff. Run on PRs to the default branch.
B5. backtest_montecarlo.py has its own PERIODS_PER_YEAR without 5m/15m; use one
    shared constant from the backtesting package. — done in this PR (stacked on #26)
B6. Low priority: run_backtest loops with `.iloc` per bar (slow on 15m). Switch
    to numpy arrays; add a test proving identical results. — done in this PR (stacked on #26)
B7. Stale branches (ppo-training-script, finish-backtest-montecarlo,
    fix-codex-pr16-review): list them for the owner; do not delete without approval.

## Suggested order
A1 → A2 → A3 → A4/A5 together → B1/B2/B4 → A6 → the rest.

When a task is done, mark it here (e.g. "A1 — done in #NN") in the same PR.
