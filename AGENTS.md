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
- Diagnostics and experiments are judged on the validation slice only. The 2025
  test slice is used once per candidate that already passed its gates on
  validation; the 2026 holdout stays closed until a candidate passes the test.
- One PR per task, branched from `feature-ai-trading-bot`, with tests; never push to the default branch.
- A PR that changes result numbers in the README must explain in its description
  WHY they changed: which folds, parameters or trades moved, old vs new, and
  which code change caused it. "Reran, new numbers" is not enough.

## A. Methodology (priority order)

A1. Fresh holdout (2026) — done in #20
- Dev data stays 2020-01-01..2025-12-31 (the 2025 test slice has already been
  looked at, so it is no longer a clean test).
- Add a final holdout from 2026-01-01 to the last complete month. Make the
  data end default "last complete month" and handle a 404 for an unpublished
  month gracefully.
- Add an explicit `--holdout` flag to evaluate_ppo.py and walkforward.py. Without
  it the holdout is never loaded. Append every holdout run (timestamp, model,
  args, metrics) to `runs/holdout_log.jsonl` so peeking is visible.
- Accept: holdout is unreachable by default; test proves dev/holdout don't overlap.

A2. EMA warm-up too short (walk-forward) — done in #21; superseded by C1
    (5×slow left x/100 and x/200 flat in the early folds, see C1)
- With `ewm(adjust=False)`, after exactly `slow` bars the first price still has
  (1-2/(s+1))^s ≈ e^-2 ≈ 13.5% weight, for any span. Signals at the start of
  every train and test window are biased.
- Fix: warm up on up to 5×slow bars of prior history (weight ≈ e^-10), in both
  `_evaluate_test_window` and train-window parameter selection. Prior bars feed
  the indicator only and never count in metrics/trades.
- Accept: test that the signal at test start matches the signal computed on the
  full history; existing no-lookahead/fold-boundary tests still pass.

A3. Monte Carlo on out-of-sample returns — done in #22
- backtest_montecarlo.py bootstraps in-sample returns from a bull market, so
  "P(loss) 2.4%" is optimistic. Add MC on the chained walk-forward OOS returns
  (`walkforward.py --mc`). Label the in-sample MC output as in-sample.
- Use a circular or stationary bootstrap: block starts are now uniform on
  [0, n-block], so the last bars are underrepresented.

A4. Multi-seed evaluation — done in #23; verdict rule tightened in C3
- New `evaluate_seeds.py`: run every `runs/ppo/seed_*/best/best_model.zip` on the
  same test slice with the existing aligned baselines.
- Output a per-seed table, median and IQR of return/Sharpe/max DD, and the count of
  seeds beating EMA 20/50 and buy-and-hold. Verdict is "no edge" unless a clear
  majority beats EMA 20/50.

A5. Evaluation fairness — done in #23
- `run_policy` ends with an open position and pays no exit cost; `run_backtest`
  baselines do. Charge the exit cost at the end of evaluation (reporting only,
  not in training reward).

A6. Interval-dependent feature scaling (rl/features.py) — done in #25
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

B1. — done in #24. Remove these from tracking with `git rm --cached` (already in .gitignore):
    ta-lib-0.4.0-src.tar.gz, ta-lib-0.4.0-src.tar.gz.1, ta-lib/config.status,
    trading_ai_project.egg-info/, trading_ai_project/database/trading_data.db,
    trading_ai_project/performance.png, trading_ai_project/models/ppo_trading_agent.zip
B2. — done in #24. Move legacy code to `legacy/` (gym_env.py, train_agent.py, evaluate_agent.py,
    backtest.py, root test_*.py, main.py, config.yaml, utils/, api/, pine_scripts/,
    database/, install.sh, verify_install.py, inspect_client.py, etc.) after
    checking nothing in the new code imports it. Rename requirements.txt
    (CUDA pins, pyodbc, ln-markets) to requirements-legacy.txt.
B3. Replace setup.py with pyproject.toml; scripts must not depend on the cwd. — done in #27 (stacked on #26)
B4. — done in #24. GitHub Actions: pytest with requirements-backtest.txt + gymnasium (no torch),
    plus ruff. Run on PRs to the default branch.
B5. backtest_montecarlo.py has its own PERIODS_PER_YEAR without 5m/15m; use one
    shared constant from the backtesting package. — done in #27 (stacked on #26)
B6. Low priority: run_backtest loops with `.iloc` per bar (slow on 15m). Switch
    to numpy arrays; add a test proving identical results. — done in #27 (stacked on #26)
B7. Stale branches (ppo-training-script, finish-backtest-montecarlo,
    fix-codex-pr16-review): list them for the owner; do not delete without approval.

## C. Review follow-ups (Dec 2026)

C1. Walk-forward warm-up handicaps slow EMAs in early folds (fixes A2) — done in #30 (stacked on #29)
- Problem: with 5×slow warm-up and data starting 2020-01-01, EMA x/200 needs
  1000 bars of history. In folds 1–2 (test 2022) it is flat for the WHOLE
  730-bar train window, gets Sharpe 0 by definition, and can still be selected
  (it wins whenever every active candidate has a negative Sharpe). In folds 3–6
  it is active for only ~94–640 of 730 train bars, x/100 is partly flat in
  folds 1–3, and Sharpe is compared across unequal active windows. The README
  drop from +89.1% to +15.1% (#21) is mostly 2022 H2 (5/100 flat 0% → 10/50
  −33.1%) and 2023 H1 (20/200 +33.9% → 30/50 +22.1%), i.e. likely this
  artifact, not evidence that re-optimising hurts.
- Fix:
  1. Load daily history from 2017-08-01 (first BTCUSDT month on Binance) as
     indicator warm-up ONLY. Fold structure, metrics and OOS windows stay
     exactly as now (first train window starts 2020-01-01, first test 2022 H1),
     so results stay comparable. Pre-2020 bars never count in any metric,
     trade or Sharpe.
  2. Set EMA_WARMUP_MULTIPLIER to 3 (seed weight ~e^-6 ≈ 0.25%, negligible).
     Leave rl.features.WARMUP_BARS (250) unchanged so trained models stay valid.
  3. Eligibility: a grid candidate may only compete in a fold if it has full
     warm-up history before that fold's train window, so every competing
     candidate is active over the entire train window. Report excluded
     candidates per fold.
- Accept: test that with warm-up history every eligible candidate's signal is
  live from the first train bar; test that an ineligible candidate is never
  selected; rerun `python walkforward.py` and update the README with a per-fold
  old-vs-new table explaining every change (see the README rule in Invariants).
  Revisit the "re-optimising actively hurt" conclusion based on the rerun.

C2. Calibrate the 0.1% missing-bar limit on real data (from A7) — done in #29
- The limit was only tested on synthetic data. If Binance outages in 2020–2021
  exceed 0.1% of 15m bars, `load_data` raises and default PPO training no
  longer starts.
- Run on real data for 1m, 15m, 1h, 4h, 1d over 2020-01-01..2025-12-31 and put
  missing_pct + largest gaps for each in the PR description and README.
- If any interval used by default exceeds the limit: do NOT change the
  threshold or the gap handling yourself. Report the numbers and stop; the
  owner decides how gaps are handled.

C3. Tighten the multi-seed verdict (evaluate_seeds.py, from A4) — done in #31; superseded by D1
    (compared only against EMA 20/50, see D)
- Now "edge" = strict majority beats EMA 20/50 on total return + median beats
  it. In a bull period an agent that is simply long more often passes that.
- New three-state verdict:
  - "inconclusive" if fewer than 5 seeds;
  - "edge" only if a strict majority beats EMA 20/50 on BOTH total return and
    Sharpe AND the median seed beats it on both;
  - otherwise "no edge".
- Accept: tests for all three outcomes, including a high-return/low-Sharpe case
  that must not be "edge".

C4. Holdout log must not mix dev and holdout Monte Carlo (from A3) — done in #31
- `walkforward.py --holdout --mc` logs a Monte Carlo over the full 2022–2026 OOS
  curve inside the holdout log. Run the MC for the log on the holdout slice
  only (same slicing as `holdout_slice_summary`), and if the full-curve MC is
  kept, store it under a key that says dev+holdout.

## D. PPO 15m results follow-ups (from #32, Dec 2026)

Context: the first 5-seed run (#32) got verdict "edge" from the C3 rule, but
the policies collapsed to constant actions: seeds 0/2/4 stayed mostly long with few trades (2, 3 and 5 entries;
≈ buy-and-hold, −9.1% to −9.4% vs −9.6%), seed 1 made one trade, seed 3
stayed in cash. C3 only compared against EMA 20/50, which is a strawman on
15m: 317 round trips × ~0.30% cost = 0.997^317 ≈ 0.39, so costs alone are
about −61% (EMA's gross was roughly +8%). Any strategy that barely trades
beats it. The C3 rule was wrong, not the agents' "skill".

D1. Fix the verdict rule (evaluate_seeds.py) — HIGH — done in #34
- "edge" only if a strict majority of seeds AND the median seed beat ALL
  of: buy-and-hold, cash (flat, 0% return), and EMA 20/50, on BOTH total
  return and Sharpe. Keep "inconclusive" below 5 seeds.
- Degenerate-policy check, before the edge check: per seed, record
  exposure_pct (% of test bars in a long position) and num_trades. A seed
  with exposure < 5% or > 95%, or fewer than 10 trades, is "constant
  policy". If a majority of seeds is constant policy, the verdict is
  "degenerate (constant policy)", never "edge".
- Add exposure_pct to the per-seed result JSON and the summary table.
- Accept: tests for each outcome, including exactly the #32 pattern
  (beats EMA, ≈ buy-and-hold, 0–5 trades) → must be "degenerate".

D2. Correct the #32 write-up — HIGH, together with D1 — done in #34
- Re-judge the existing results/ppo-15m-2026-12 JSONs with the D1 rule
  (no retraining; trades 0–5 already make every seed a constant policy).
- Update SUMMARY.md and the README section: remove the bold **edge**,
  state the new verdict, and explain why it changed (rule fixed, numbers
  unchanged), per the README-change rule.

D3. Record evaluation command and checkpoint — done in b6577e7 (best model,
    evaluate_ppo.evaluate_model, command in SUMMARY.md).

D4. Diagnose the collapse before spending more compute — done in #35 (diagnose_collapse.py); findings: see E0 and section E
- From the Kaggle version output (runs/seed_*/eval/evaluations.npz,
  checkpoints, tb/), per seed report: validation reward per evaluation,
  at which evaluation the best model was saved, policy entropy over
  training, and exposure_pct of every checkpoint on validation and test.
- Answer explicitly: was the best model constant already at the first
  evaluations? Was validation a rising market, so "always long" won model
  selection? Report findings in the PR; change no training code in D4.

D5. One targeted experiment: reward excess return over buy-and-hold — done in #35; gate FAILED (Kaggle 2026-12-27), not scaled up, see section E
- Add an env/train option `--reward {absolute,excess}`; default stays
  `absolute` so earlier runs remain reproducible. `excess` = agent log
  return minus the market's log return over the same bar (costs still
  charged to the agent), so "always long" earns ~0 and only timing pays.
  Save the reward mode in config.json; evaluation metrics stay unchanged
  (absolute equity, same baselines).
- Optionally ent_coef 0.02 in the same experiment; change nothing else.
- Run 1 seed × 200k steps first. Only if exposure_pct on validation is
  clearly between 5% and 95% and varies over time, run 5 seeds × 1M.
- If the policy still collapses, report that as the result (no signal after
  costs on 15m with these features). Then propose 1h/4h as the next step
  instead of tuning further on the same 2025 test slice.
- Holdout stays closed until a candidate passes D1 on the test slice.

## E. Is there any signal? (after D4/D5, Dec 2026)

Context: D5 (excess-over-buy-and-hold reward, ent_coef 0.02, 1 seed × 200k)
failed its gate. Best model was the 25k checkpoint (exposure 95.7%, 1 trade,
−9.57% ≈ buy-and-hold). D4 showed: validation best right at 25k and worse
after; entropy kept falling; exposure per checkpoint flipped between
constants (98.9% → 0% → 95.5% → 0%). With excess reward the agent must
predict the sign of the next 15m return; if that is mostly noise, PPO
follows the trend of the current 2016-bar training windows and flips
between all-in and all-out. So first establish whether these features
predict returns at all, cheaply and without RL.

E0. Record D4/D5 — done in #37 (results/ppo-15m-d5-2026-12/)
- Commit the D5 run summary and the D4 findings (validation curve, best
  checkpoint, entropy, exposure per checkpoint) to results/ppo-15m-d5-2026-12/
  with command and commit hash. Mark D4/D5 done. No README claims beyond
  "D5 gate failed, not scaled up", with that explanation.

E1. Supervised signal probe (`signal_probe.py`) — done in #37, gate NO-GO (results/signal-probe-2026-12/)
- Data: dev data only, and only the train+validation part (first 85%). The
  2025 test slice and the 2026 holdout are NOT touched by E1.
- Features: rl.features v2 (the PPO observation features, without the
  agent-state ones such as position and unrealised PnL).
- Targets: forward log return over h bars. 15m: h ∈ {1, 4, 16, 96};
  1h: h ∈ {1, 4, 24}; 4h: h ∈ {1, 6}.
- Validation: walk-forward folds with a purge/embargo gap of h bars between
  train and test (overlapping targets otherwise leak).
- Models with fixed settings (no tuning outside the train fold): ridge or
  logistic regression, and sklearn HistGradientBoosting.
- Per (interval, horizon, model) and per fold report: Spearman IC, hit rate,
  and a cost-aware long/cash rule (long only when the predicted h-bar return
  exceeds the round-trip cost of ~0.30%, hold at least h bars) backtested
  with run_backtest against buy-and-hold and cash: return, Sharpe,
  exposure_pct, trades. IC confidence interval via block bootstrap with
  blocks of at least h bars.
- Report the number of combinations tried (multiple testing); a single
  marginal pass among ~20 combinations is not a finding.
- Gate "signal": a combination with mean IC > 0.02, IC > 0 in at least 75%
  of folds, a 95% CI excluding 0, AND the cost-aware rule beating BOTH
  buy-and-hold and cash on return and Sharpe in a majority of folds.
- Dependencies: add scikit-learn to a separate requirements-research.txt; unit
  tests (synthetic data with a planted signal and with pure noise) must pass in CI.
- Output: results/signal-probe-2026-12/ (table + command + commit hash).
- If nothing passes: conclusion "no exploitable signal in these features
  after costs". Stop RL work on this feature set; write a short proposal for
  new information sources (e.g. funding rates, volume structure) and wait
  for the owner to decide. Do not start E2.

E2. PPO redesign — ONLY if E1 passes, use the passing interval/horizon — not started (E1 NO-GO)
- Decision interval: the agent acts every k bars, k = the passing horizon
  (env option, default 1 keeps old behaviour).
- Position size instead of all-or-nothing: discrete actions
  {0, 0.25, 0.5, 0.75, 1}, costs proportional to the change in position.
- Larger rollouts so one window's trend cannot dominate an update
  (n_steps × n_envs covering many episode windows; longer episodes).
- Baseline to beat: the E1 cost-aware rule on the same interval/horizon,
  plus buy-and-hold and cash, judged with the D1 rule.
- Gate: 1 seed × 200k, judged on VALIDATION only: exposure must vary over
  time (not constant) and the agent must beat the E1 rule on validation.
  Only then 5 seeds × 1M; only a candidate that passes is evaluated on the
  2025 test slice, once.

## F. Range / mean-reversion bot (owner's idea, Dec 2026)

Context: E1 found a small but consistent short-horizon IC (0.02–0.03 at
1–4 bars on 15m/1h, positive in all folds), typical of short-term reversal,
but the average predicted move stayed below the ~0.30% round-trip cost. A
range bot only trades extremes ("buy a drop below the range, sell back inside
or at the top"). Hypothesis: the reversal concentrates in those extremes and
is large enough there to beat costs. The owner's MT5 EA BTC_Weekend_Mean_Rev
(weekend-only, RSI + Bollinger Bands, exit at the middle band) is this type of
strategy. Long-only spot: "sell at the top" means exit to cash.

Known failure modes to measure, not explain away: buying every dip in a crash
(2022), many small wins with rare large losses (Sharpe looks fine until it
doesn't), and fills assumed at the band touch.

F1. Event study — no strategy yet — HIGH, do first — done, gate NO-GO (results/range-event-study-2026-12/)
- Data: same as E1: dev data, first 85% only (train+validation). The 2025
  test slice and the 2026 holdout are not touched. Intervals 15m, 1h, 4h.
- Event: z = (close − SMA_20) / std_20 of close crosses below −k
  (first bar of the crossing only), k ∈ {2, 2.5, 3}. Signal at the close of
  bar t, entry at the open of t+1 (invariant).
- Outcome: return from open t+1 to close t+h, h ∈ {4, 16, 48, 96} bars,
  minus 0.30% round-trip cost. Also report the excess over the
  unconditional forward return over the same h and folds (drift baseline).
- Overlap: an event within h bars of a previous counted event is merged
  into it (no double counting in crashes).
- Per combination and per fold (same 5 folds as E1): number of events,
  mean net return, hit rate, worst event return.
- CI: bootstrap over time blocks (e.g. calendar months), not over events,
  because events cluster in crashes.
- Report the number of combinations tried (3 intervals × 3 k × 4 h = 36).
- Descriptive breakdowns (not separate gates): weekend (Sat/Sun UTC) vs
  weekday events; events while daily close < daily SMA 200 vs above.
- Gate "reversal edge": a combination with mean net return > 0 AND mean
  excess > 0, 95% CI of the net return excluding 0, net return positive in
  ≥ 4 of 5 folds, ≥ 30 events in total and ≥ 5 per fold, AND at least one
  neighbouring combination (adjacent k or h, same interval) also positive
  (no isolated lucky cell).
- Output: results/range-event-study-2026-12/ (table + command + commit hash).
- If nothing passes: conclusion "no reversal edge after costs at these
  extremes"; F2/F3 do not start.

F2. Range bot with market orders — ONLY if F1 passes; use the passing interval — not started (F1 NO-GO)
- Rules (long/flat signal built causally as a state machine, fed to
  run_backtest, so fills stay at the next open with normal costs):
  entry after an event (z ≤ −k); exit at the first of: target reached
  (middle band z ≥ 0, or upper band z ≥ +2), time stop after H bars
  (H = F1's passing h), hard stop when close < entry − m × std_20 at entry.
- Grid fixed in advance: k ∈ {2, 2.5, 3} × target ∈ {middle, upper} ×
  m ∈ {1.5, 3} = 12 combinations. Parameters chosen per fold on train
  (Sharpe, eligible candidates only), like the EMA walk-forward; judged on
  the walk-forward OOS folds inside dev data.
- Pre-declared variants, each judged on its own and counted in multiple
  testing: (a) base; (b) weekend-only entries, Sat/Sun UTC (the owner's EA);
  (c) no entries while daily close < daily SMA 200 (computed causally).
- Pre-registered pass criteria, on the chained OOS result AND per fold:
  net return > 0 (beats cash); Sharpe > buy-and-hold Sharpe; max drawdown <
  buy-and-hold max drawdown; profitable in ≥ 3 of 5 folds; ≥ 20 trades in
  total. Always report exposure_pct, worst trade, longest losing streak.
  Beating buy-and-hold on total return is NOT required (low-exposure
  strategy), but every criterion above is fixed before running.
- Only a variant that passes goes to the 2025 test slice, once. Holdout
  stays closed.

F3. Limit orders — ONLY after a variant passes F2; separate variant — not started (F1 NO-GO)
- Engine option: a limit buy at the band level placed at the close of bar t
  for bar t+1. It fills only if low(t+1) < limit (price trades THROUGH the
  limit; touching it is no fill), at the limit price, with no slippage and
  the configured maker fee. Unfilled orders are cancelled after N bars
  (fixed in advance). Exits stay market orders at the next open
  (conservative) unless a second pre-declared variant uses the same
  through-rule for limit exits.
- Report fill rate next to the F2 market-order result; the limit variant
  must pass the same F2 criteria to count.
- Tests: synthetic bars where low == limit → no fill; low < limit → fill at
  the limit price.

Parked (owner decides later): E1's proposals for new information sources
(funding rates / open interest, taker buy/sell imbalance, regime context).
Taker-buy volume is already in the Binance klines if a cheap probe is wanted.

## G. Grid bot (owner's question, Dec 2026)

Context: exchange grid bots (e.g. OKX Spot/Swing Grid) are the retail form of
the range idea: limit buy orders on levels below the price, limit sells above,
inside a fixed range. Marketplace "APR" figures are often GRID APR (profit from
completed buy+sell pairs only), which excludes the profit/loss on the BTC the
bot holds; Bybit's own worked example shows a grid APR of 528% next to a total
APR of 13%. A grid buys every decline and sells every rise, so it only earns
more than a rebalancing portfolio if the price oscillates more than a random
walk at the grid's spacing; otherwise grid profit is on average eaten by the
inventory loss. F1 found no reversal at 2σ extremes, but a grid works at ~1%
spacing, so test it directly. Fees are lower here: limit orders on OKX spot pay
the maker fee (~0.08% per side for a regular account).

G1. Grid-bot backtest — done in #43, gate NO-GO (results/grid-bot-2026-12/)
- Data: dev data, train+validation part only (through 2025-02-06), 1m bars
  (needed: a grid fills on intrabar moves). Binance BTCUSDT as a proxy for
  OKX BTC/USDC; say so in the write-up. 2025 test slice and holdout untouched.
- Grid: geometric, 100 levels, range = start price × [0.7, 1.4] (similar
  shape to the owner's OKX example), starting 50% in BTC / 50% in USDC as
  exchange grids do. Variant (b), pre-declared: when the price has been
  outside the range for 7 consecutive days, stop (realising the inventory
  result) and restart a new range around the current price.
- Fills: a limit order fills only if the 1m bar trades THROUGH the level
  (low < buy level, high > sell level), at the level price, maker fee 0.08%,
  no slippage. No buy and its paired sell in the same 1m bar (no same-bar
  round trips, since the order inside a bar is unknown).
- Windows: 114-day runs (like the owner's example) started at the first day
  of every month in the data; report the distribution, not one path.
- Benchmarks per window, same fees: buy-and-hold, cash, and a 50/50
  BTC/USDC portfolio rebalanced daily (a grid is a fine-grained rebalancer,
  so this is the fair bar).
- Report per window and as median/quartiles: total return, Sharpe, max
  drawdown, grid profit vs inventory PnL (the decomposition the "APR" hides),
  "grid APR" next to "total APR", number of completed grid cycles, and % of
  time outside the range.
- Pre-declared sensitivity row: maker fee 0.10% per side.
- Gate "grid edge": the median window beats the 50/50 rebalanced portfolio
  on BOTH total return and Sharpe, the grid beats it in ≥ 60% of windows, and
  the worst window is reported next to buy-and-hold's worst window.
- Output: results/grid-bot-2026-12/ (table + command + commit hash).
- Tests (synthetic 1m data): a pure oscillation inside the range yields
  positive grid profit; a straight decline below the range leaves the bot
  100% in BTC with grid profit ~0 and a loss equal to holding that inventory;
  a bar touching a level exactly does not fill.
- If the gate fails: conclusion "grid profit does not beat rebalancing after
  fees"; nothing further on grids.
- If it passes: no live money. The owner decides on a forward test (e.g. an
  exchange demo account) first; the holdout stays closed until then.

## H. Band rebalancer: a grid without a range (Dec 2026)

Context: the owner wants a self-adjusting grid, possibly with a stop-loss on
hard drops. Our own data argues against a stop on a grid: a grid buys dips and
a stop sells them; G1's restart variant (realise after 7 days outside the
range) did worse than the plain grid (40% vs 47% windows won; 2020-02 window
−22.6% vs +4.0%). A grid's real problems are its range (sells out in rallies,
100% long below the range). A constant-weight portfolio rebalanced on bands
is the same mechanism without a range: every rebalance is a "grid line hit",
it works at any price, and exposure never exceeds the target weight. Its
excess growth over holding the same weight comes from rebalancing a volatile
asset, roughly w(1−w)·σ²/2 per year (≈4–6% at w=0.5 and σ 60–70%) — no
forecast needed, but it lags buy-and-hold in strong trends. The only addition
tested is one fixed, standard trend brake.

H1. Band-rebalancer backtest — done in this PR (A fails gate, B passes gate but dropped by B-vs-A rule; results/band-rebalancer-2026-12/)
- Data: dev train+validation only (through 2025-02-06), 1h Binance BTCUSDT
  bars. Daily bars from 2017-08 may be loaded as SMA warm-up only (as in C1);
  they never count in any metric. 2025 test slice and holdout untouched.
- Execution: weights checked at each 1h close, trades at the next open, spot,
  maker fee 0.08%, no slippage (rebalancing via resting limit orders).
- Variant A: target 50% BTC / 50% stablecoin; rebalance back to target when
  the BTC weight deviates more than 2.5 percentage points.
- Variant B: as A, but target 20% BTC while the daily close is below the
  daily SMA 200 (computed at the daily close, effective from the next bar),
  50% otherwise; a target switch rebalances at the next open.
- No other variants, no optimisation of the band, the 20%/50% levels or the
  SMA length.
- Sensitivity rows (reported, never used to pick): band 5 percentage points;
  costs 0.10% taker + 0.05% slippage.
- Benchmarks, same costs: buy-and-hold; cash; 50/50 rebalanced daily (as in
  G1); 50/50 bought once and never rebalanced (isolates the rebalancing
  effect); the G1 base grid (reuse results/grid-bot-2026-12 per window).
- Evaluation: (1) one chained run 2020-01-01..2025-02-06; (2) the same 58
  monthly-start 114-day windows as G1, for a direct comparison; (3) 365-day
  windows with monthly starts (overlapping; say so).
- Report: total return, CAGR (chained run), Sharpe (daily), max drawdown,
  worst window, longest time under water, number of trades, turnover, fees
  paid, average BTC weight, and for B the % of time at 20%.
- Gate (pre-registered), per variant:
  - chained-run max drawdown ≤ 60% of buy-and-hold's max drawdown;
  - chained-run Sharpe ≥ buy-and-hold's Sharpe;
  - worst 114-day window better than the G1 grid's worst (−46.34%).
  Variant B is only kept if it ALSO beats A on Sharpe and max drawdown in the
  chained run and in a majority of the 365-day windows; otherwise B is dropped.
- Tests (synthetic): a pure oscillation ends A above the never-rebalanced
  50/50; a straight rise ends A below buy-and-hold; the BTC weight never
  exceeds target + band at a trade decision; B switches target one bar after
  the daily close crosses the SMA (no lookahead).
- Output: results/band-rebalancer-2026-12/ (table + command + commit hash).
- If no variant passes: write that down; no further work on this line.

H2. 2025 test slice — done in this PR (variant B, owner decision)
- Owner decision 2026-12-27: proceed with variant B through H2/H3
  despite the B-vs-A drop in H1 (B had passed the H1 gate). No
  parameters changed. B on 2025-02-07..2025-12-31: -7.09%, Sharpe
  -0.39, max DD -12.98% vs buy-and-hold -9.30% / -0.05 / -32.02%.
  Drawdown criterion holds, Sharpe criterion missed in this down
  slice; not a contradiction of H1, so H3 proceeded.
  (results/band-rebalancer-h2h3-2026-12/)

H3. 2026 holdout — done in this PR (variant B, once, logged)
- Run with `--holdout`, logged in `runs/holdout_log.jsonl` (copy in
  results). 2026-01-01..2026-11-30 (last complete month; December
  not yet in the archive): B -5.53%, Sharpe -0.42, max DD -12.37%,
  brake on 74.6% of the time, vs buy-and-hold -32.04% / -0.72 /
  -39.53%. All three H1 gate criteria pass on the holdout. No
  changes afterwards.

H4/H5. Forward test and live — owner only, outside the repo
- The repo produces a one-page rules sheet for the passing variant (targets,
  band, brake, costs, expected drawdown range from H1–H3). No live trading or
  order code in the repo (invariant).
- The owner runs it 2–3 months on a demo account or with a small amount on
  spot, compares real fills and fees with the backtest, and only then decides
  on real money, with a strategy-level stop fixed in advance (e.g. stop and
  review when the live drawdown reaches 1.5× the worst backtest drawdown).

## Suggested order
H1 → (H2 only if H1 passes) → (H3 only if H2 holds) → B7. H4/H5 are the owner's.

When a task is done, mark it here (e.g. "H1 — done in #NN") in the same PR.

## Review guidelines
For every PR, besides normal code review, check:
- If README result numbers changed: does the PR description explain which
  folds/parameters/trades moved and which code change caused it? If not, flag it.
- Does any signal or feature use data after bar t, or fill at anything other
  than the open of t+1?
- Do strategy and baselines pay the same costs over the same bars?
- Can holdout (2026+) data be loaded without an explicit `--holdout`?
- Do comparisons (parameter selection, seed verdicts) compare candidates over
  the same bars and on risk-adjusted terms, not only total return?
- Does a verdict or claim of edge also beat the trivial policies (buy-and-hold,
  cash), and is the policy not constant (exposure, number of trades)?
- Was anything evaluated on the 2025 test slice or the holdout that should have
  been judged on validation only? Do forward-return targets have a purge gap?
- Event studies: are overlapping/clustered events merged, and is the CI
  bootstrapped over time blocks rather than individual events?
- Limit orders: is a fill only counted when price trades through the limit?
- Grid or bot results: is total PnL (including the held inventory) reported,
  not only grid profit / grid APR?
