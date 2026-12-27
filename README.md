# AI Trading Project

Research project for Bitcoin trading strategies: a PPO reinforcement-learning
agent (Stable-Baselines3 + Gymnasium) plus an honest, dependency-light
backtesting and Monte Carlo toolkit.

> **Risk disclaimer:** This is research/education software, not financial
> advice. Backtests and Monte Carlo simulations describe the past and
> resampled versions of it; they do not predict future returns. Crypto is
> volatile — the example below had a maximum drawdown over 50%. Never trade
> money you cannot afford to lose, and never connect live API keys to
> untested code.

## Backtest + Monte Carlo (new)

The `trading_ai_project/backtesting` package needs only numpy/pandas:

```bash
pip install -r requirements-backtest.txt
pip install -e .                              # package importable from any cwd
python backtest_montecarlo.py                 # BTCUSDT 1d, 2020-2025
python backtest_montecarlo.py --fast 10 --slow 30 --plot backtest_report.png
python backtest_montecarlo.py --interval 1h --start 2023-01-01 --end 2025-12-31
```

### Data source

Market data comes from **Binance's public data archive**
(`data.binance.vision`, monthly spot klines). It was chosen because it is
free, needs **no API key or account**, and a published month file never
changes, so runs are reproducible. Downloads are cached in `data/cache/`
(git-ignored) and validated (OHLC sanity, duplicates, missing bars) before
use. Downloads are verified against Binance's published SHA256
`.CHECKSUM` when available (the checksum is cached next to the ZIP and
re-checked offline on later loads), and transient download errors are
retried with exponential backoff (a 404 for an unpublished month is not
retried). Missing bars are reported as a count and percentage with the
largest gaps; intraday data with more than 0.1% of bars missing is
rejected outright instead of silently bridging gaps (daily data only
warns). No live trading and no real orders are involved.

Measured missing bars on real BTCUSDT archive data, 2020-01-01 –
2025-12-31 (brief C2, measured 2026-12-13 with the loader's own
`DataQuality` counting; reproduce per interval with e.g.
`python -c "from datetime import date; from
trading_ai_project.backtesting import download_klines;
print(download_klines('BTCUSDT', '15m', date(2020,1,1),
date(2025,12,31))[1])"`):

| Interval | Expected bars | Missing | Missing % | Largest gap (UTC) |
|---|---:|---:|---:|---|
| 1d | 2,192 | 0 | 0.000% | — |
| 4h | 13,152 | 1 | 0.008% | 2020-02-19 12:00 (1 bar) |
| 1h | 52,608 | 31 | 0.059% | 2020-02-19 12:00–16:00 (5 bars) |
| 15m | 210,432 | 152 | 0.072% | 2020-02-19 11:45–17:15 (23 bars) |
| 5m | 631,296 | 462 | 0.073% | 2020-02-19 11:40–17:25 (70 bars) |
| 1m | 3,156,480 | 2,325 | 0.074% | 2020-02-19 11:36–17:29 (354 bars) |

Every interval — including the defaults (15m training, 1d backtest) —
is below the 0.1% intraday limit, so default training/backtests load
fine; the margin at 15m is real but not large (0.072% vs 0.100%).
The gaps are exchange outages, mostly in 2020–2021: after the
2020-02-19 outage (~5.9 hours) the next largest are 2021-04-25
(~4.7h), 2021-08-13 (~4.5h), 2020-12-21 (~3.8h) and 2020-06-28
(~3.3h). Note the limit is a share of the whole loaded period: a
shorter load window concentrated on 2020–2021 can exceed 0.1% even
though the full dev period does not.

Largest gaps per interval (UTC, missing bars): 4h — 2020-02-19 12:00
(1). 1h — 2020-02-19 12:00–16:00 (5), 2021-08-13 02:00–05:00 (4),
2020-06-28 02:00–04:00 (3), 2020-12-21 15:00–17:00 (3), 2021-04-25
05:00–07:00 (3). 15m — 2020-02-19 11:45–17:15 (23), 2021-04-25
04:15–08:30 (18), 2021-08-13 02:00–06:15 (18), 2020-12-21
14:15–17:45 (15), 2020-06-28 02:00–05:15 (14). 5m — 2020-02-19
11:40–17:25 (70), 2021-04-25 04:05–08:40 (56), 2021-08-13
02:00–06:25 (54), 2020-12-21 14:10–17:55 (46), 2020-06-28
02:00–05:25 (42). 1m — 2020-02-19 11:36–17:29 (354), 2021-04-25
04:01–08:44 (284), 2021-08-13 02:00–06:29 (270), 2020-12-21
14:10–17:59 (230), 2020-06-28 02:00–05:29 (210). 1d has no gaps.

### How the backtest stays honest

- Signals use only data up to bar *t*'s close; orders execute at bar
  *t+1*'s **open** — no lookahead bias.
- Every fill pays fees (default 10 bps/side) and adverse slippage
  (default 5 bps).
- Results are always shown next to a buy-and-hold benchmark with the same
  costs, with return, CAGR, Sharpe, max drawdown, trade count and win rate.
- Monte Carlo uses a **circular block bootstrap** of strategy returns
  (blocks keep volatility clustering intact; block starts are uniform
  over all bars and wrap around the end, so the last bars are not
  underrepresented), with a fixed seed for reproducibility. It reports
  final-equity and drawdown percentiles, probability of loss and
  probability of a >50% drawdown ("ruin"). The Monte Carlo in this
  section is **in-sample**: it resamples the same bull-market period the
  parameters were effectively chosen on, so treat its probabilities as
  optimistic. For out-of-sample Monte Carlo see `walkforward.py --mc`
  below.

### Example results (BTCUSDT 1d, 2020-01-01 – 2025-12-31, 2,192 bars)

EMA 20/50 crossover, 10,000 starting balance, 10 bps fee + 5 bps slippage.
The signal stays flat for the first 3×slow bars (EMA warm-up: after only
`slow` bars the seed price still carries ~13.5% weight; after 3×slow
it is ~0.25%, brief C1). Reproduce with
`python backtest_montecarlo.py`:

| | Strategy | Buy & hold |
|---|---|---|
| Final equity | 90,610 (+806%) | 121,356 (+1,114%) |
| CAGR | +44.3% | +51.5% |
| Sharpe | 1.08 | 0.99 |
| Max drawdown | −51.8% | −76.6% |
| Trades / win rate | 16 / 50% | 1 / — |

In-sample Monte Carlo (2,000 circular block-bootstrap simulations,
block size 20, seed 42; reproduce with `python backtest_montecarlo.py`):
median final equity 85,718; 5th–95th percentile 13,238 – 660,561;
probability of loss 2.8%; probability of a >50% drawdown 45.3%.
(These in-sample numbers rose from 84,708 / median 81,234 in brief C1
because the EMA warm-up multiplier went 5→3, so the signal goes live
100 bars earlier in 2020 and catches more of that year's rise; same
16 trades, different entry/exit timing. That is a warm-up convention
change, not new edge — see the walk-forward section.)
These probabilities are **in-sample** and optimistic — compare the
out-of-sample Monte Carlo below.

Read that carefully: over this strongly rising period the strategy
**underperformed simply holding Bitcoin**, in exchange for a smaller (but
still brutal) drawdown. Parameter choice matters a lot, which is exactly why single backtests
should not be trusted without out-of-sample testing.

## Walk-forward / out-of-sample testing

```bash
python walkforward.py                        # BTCUSDT 1d, 2020-2025
python walkforward.py --mc                   # + Monte Carlo on OOS returns
python walkforward.py --train-bars 730 --test-bars 182 --plot wf.png
```

Rolling folds of 2 years train / ~6 months test. In each fold the EMA
parameters are chosen from a small grid (fast 5/10/20/30 × slow
30/50/100/200) by train Sharpe **only**, then judged on the following test
window. Up to 3×slow bars before each train and test window only feed
the indicator (EMA warm-up, so early signals are not seed-biased); no
warm-up trades are counted. For daily data, history from 2017-08-01
(first BTCUSDT bar 2017-08-17; 867 bars before 2020) is loaded as
warm-up only, so even EMA x/200 has full warm-up before the first
train window. A candidate without full warm-up history before a
fold's train window is excluded from that fold (reported in the
output): otherwise it would sit flat through warm-up, get Sharpe 0
by definition, and could win in a downtrend while being compared
over a shorter active window than the other candidates (brief C1). Test windows are chained into one
out-of-sample (OOS) equity curve, compared with buy-and-hold over the same
windows. Positions are **not** carried across fold boundaries: a position
still open at a fold's last bar is closed at that close, paying fee +
slippage, and the next fold starts flat and pays entry costs again if its
signal is long (buy-and-hold pays the same fold-end exit and re-entry, so
the comparison stays fair). That costs one extra round trip per fold
boundary with an open position, in exchange for independent, chainable
folds. It is not guaranteed conservative: closing at the fold-end close
and reopening at the next fold's first open also skips the close-to-open
move between folds, which helps when that gap is down and hurts when it
is up. The output also reports how many parameter
configurations were tried per fold (15 of the 16 grid combinations are
valid fast<slow pairs), so the multiple-testing behind the chosen
parameters stays visible; `backtest_montecarlo.py` likewise reports that
it tried exactly 1 configuration.

### Walk-forward results (BTCUSDT 1d, OOS 2021-12-31 – 2025-12-31)

| Test window | Chosen EMA | Strategy | Buy & hold |
|---|---|---|---|
| 2022 H1 | 10/30 | −26.6% | −57.8% |
| 2022 H2 | 20/50 | −33.8% | −16.8% |
| 2023 H1 | 5/100 | +26.6% | +82.5% |
| 2023 H2 | 30/100 | +22.0% | +39.4% |
| 2024 H1 | 30/200 | +44.5% | +44.5% |
| 2024 H2 | 30/100 | +9.2% | +54.8% |
| 2025 H1 | 10/30 | +4.3% | +11.3% |
| 2025 H2 | 10/30 | −5.2% | −18.7% |
| 2025-12-26–31 | 5/50 | +0.0% | +0.2% |

Chained OOS: **10,000 → 11,722 (+17.2%)**, Sharpe 0.29, max drawdown
−51.9%, 22 trades, 36% win rate — versus buy-and-hold **18,105
(+81.1%)**, Sharpe 0.56, max drawdown −67.0% over the same windows.
Reproduce with `python walkforward.py`.

Why these numbers changed in brief C1 (was +15.1%, 11,506): the old
5×slow warm-up with data starting 2020 left EMA x/200 flat for the
whole train window in folds 1–2 (Sharpe 0 by definition, still
selectable) and x/100 partly flat in folds 1–3, so candidates were
compared over unequal active windows. C1 loads 2017+ history as
warm-up only, sets the multiplier to 3, and excludes candidates
without full warm-up. Per fold, old → new: fold 1 same 10/30,
−26.6%; fold 2 10/50 −33.1% → 20/50 −33.8% (slightly worse); fold 3
30/50 +22.1% → 5/100 +26.6%; fold 4 20/200 +23.1% → 30/100 +22.0%;
folds 5–9 unchanged. Net effect is small (+15.1% → +17.2%): the
warm-up artifact was real but explains only a little of the earlier
drop from +89.1% (seed-biased warm-up) to ~+15%.

Honest interpretation:

- There is still no OOS edge: re-optimised EMA parameters returned
  +17.2% over four years versus +81.1% for buy-and-hold, with a
  −51.9% drawdown. The C1 fix was expected to possibly restore part
  of the apparent edge; it did not.
- Parameters changed in 7 of 8 fold transitions (6 distinct pairs) —
  the "optimal" EMA is unstable, a classic overfitting signal. Train
  Sharpe ratios up to ~2.2 collapsed to 0.29 out-of-sample.
- Re-optimising still actively hurt: fixed EMA 20/50 over the same
  OOS windows ended at 17,038 (+70.4%, Sharpe 0.56, max drawdown
  −43.5%, unchanged by C1), far ahead of the per-fold re-optimised
  version. Parameter tuning on the train window is fitting noise.
- Compare with the in-sample 2020–2025 run above (+806%): that number
  includes the 2020–2021 bull market the walk-forward never got to trade
  out-of-sample, and parameters effectively chosen with hindsight. The
  OOS +17% over four years is the more believable figure.
- Out-of-sample Monte Carlo (circular block bootstrap of the chained
  OOS returns, 2,000 simulations, block size 20, seed 42; reproduce
  with `python walkforward.py --mc`): median final equity 11,748;
  5th–95th percentile 3,304 – 43,701; probability of loss **42.2%**;
  probability of a >50% drawdown **64.0%** (was 11,544 / 43.0% /
  67.2% before C1, tracking the slightly higher OOS curve). Versus
  the in-sample Monte Carlo above (2.8% / 45.3%), that gap is the
  overfitting story in one line: resampling returns the strategy
  actually earned out-of-sample, losing money over four years was
  roughly a coin flip.

## PPO agent (new training script)

A ready-to-run PPO setup on a rebuilt Gymnasium environment
(`trading_ai_project/rl/`), fixing the old env's flaws: observations are
normalised causal features (returns vs rolling volatility, EMA ratios,
RSI, volume z-score — no TA-Lib), actions execute at the next bar's open
(no lookahead, same rule as the backtest engine), every position change
pays the same fees+slippage as the backtest, and the reward is portfolio
log-return instead of raw currency change.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU is fine
pip install -r requirements-rl.txt
python train_ppo.py                                   # BTCUSDT 15m, 2020-2025, 1M steps
python train_ppo.py --seeds 0 1 2 3 4 --n-envs 8      # >= 5 seeds for a verdict
python evaluate_ppo.py --model runs/ppo/seed_0/best/best_model.zip
```

### Feature version

Observations are `FEATURE_VERSION = 2`: every feature scale is relative
to rolling volatility (EMA distances in units of `vol * sqrt(span)`,
`volatility_ratio = log(vol20/vol100)`, range in units of bar volatility),
so a feature means the same thing on 15m and on 1d bars. Version 1 used
fixed constants and saturated on daily bars. `train_ppo.py` records the
version in each seed's `config.json`; `evaluate_ppo.py` and
`evaluate_seeds.py` refuse to evaluate a model trained on a different
version (models without a recorded version count as version 1) instead
of silently feeding the policy observations with a different meaning.

No GPU needed: PPO with a small MLP is bottlenecked by environment
simulation, which is CPU work. Expect roughly tens of minutes per seed
for 1M timesteps on a decent multi-core CPU (machine-dependent estimate;
the env itself runs ~30k steps/s/core). Data downloads automatically
from the same Binance public archive and is cached.

### Which timeframe?

| Interval | Bars 2020–2025 | Verdict |
|---|---|---|
| 1m | ~3.15M | Mostly noise; a 15 bps round trip needs a >0.15% move just to break even, far above the typical 1-minute move. Training crawls. Allowed, but warned. |
| 5m | ~630k | Usable if you want more experience per episode. |
| **15m (default)** | **~210k** | Good balance: enough bars, moves large enough vs costs. |
| 1h | ~52k | Fine too; fewer, cleaner decisions. |

### Honest evaluation rules

- Data is split chronologically 70/15/15 into train/validation/test.
  Model selection uses validation; the test slice stays untouched until
  `evaluate_ppo.py`, which compares against buy-and-hold **and** the
  EMA 20/50 baseline with identical costs, plus a per-window breakdown.
- Train multiple seeds and look at the spread. One lucky seed is not a
  strategy.
- If the agent does not beat the EMA baseline out-of-sample, it has not
  learned anything worth trading. For trading RL that is the most common
  outcome — set expectations accordingly.
- No live trading, no API keys, no orders anywhere in this code. Do not
  connect a trained model to real money based on a backtest.

The original agent now lives under `legacy/` (see `legacy/README.md`)
and is kept for reference only; its
unnormalised observations, raw-currency reward, negligible slippage and
TA-Lib dependency are why the new env exists.

### Multi-seed evaluation

One seed proves nothing, so evaluate all of them on the same slice:

```bash
python evaluate_seeds.py                    # runs/ppo/seed_*/best/best_model.zip
python evaluate_seeds.py --holdout          # 2026 holdout; run is logged
```

Every seed is compared with the same aligned buy-and-hold and EMA 20/50
baselines and identical costs — including the exit cost for a position
still open at the end of the slice, which the baselines also pay. The
report shows a per-seed table (including exposure: % of test bars
long), median and IQR of return/Sharpe/max drawdown, and how many
seeds beat each baseline. The verdict rule is fixed in advance
(brief D1, superseding C3): **"inconclusive" with fewer than 5 seeds;
"degenerate (constant policy)" if a majority of seeds barely trade
(exposure <5% or >95%, or fewer than 10 trades); "edge" only if a
strict majority of seeds AND the median seed beat buy-and-hold, cash
(flat, 0%) and EMA 20/50 on BOTH total return and Sharpe; otherwise
"no edge".** C3 compared only against EMA 20/50, a strawman on 15m
whose trade costs alone sink it, so a near-constant policy scored
"edge" in the first run below. The report lists each criterion with
a tick or a blank so a failed verdict shows why.

### First multi-seed results (Kaggle, 2026-12-26)

These numbers are new because this was the first real training run —
previously no models had been trained, so there were no PPO numbers to
report. Five seeds × 1M timesteps at 15m were trained on Kaggle at code
commit `3871017242f436974aa92e361cbc125fb1c9c00b`, each seed separately
(`train_ppo.py --interval 15m --seeds <seed> --timesteps 1000000
--n-envs 4 --out-dir /kaggle/working/runs --cache-dir
/kaggle/working/data/cache`), ~1,005 s per seed, and evaluated on the
same 31,542-bar test slice with identical costs. Per-seed summaries are
in `results/ppo-15m-2026-12/seed_<seed>.json`; full table and verdict
in `results/ppo-15m-2026-12/SUMMARY.md`. No holdout data was used.

| | Median of 5 seeds | EMA 20/50 | Buy & hold |
|---|---:|---:|---:|
| Return | -9.13% | -58.35% | -9.64% |
| Sharpe | -0.034 | -3.190 | -0.047 |
| Max drawdown (seeds) | 0.00–35.76% | 58.64% | 35.76% |
| Trades (seeds) | 0–5 | 317 | 1 |

Verdict, re-judged under the D1 rule: **degenerate (constant
policy)**. This section originally reported "edge" under the C3 rule,
which compared only against EMA 20/50; the numbers above are
unchanged, only the verdict rule was fixed (D1/D2) — EMA's 317 trades
at ~0.30% round-trip cost lose ~61% to costs alone, so beating it
proved nothing. The agents made 0–5 trades (every seed a constant
policy; exposure was not recorded in these pre-D1 summaries), three
seeds tracked buy-and-hold (same 35.76% drawdown), one stayed flat,
and none beat cash or buy-and-hold on both return and Sharpe. No
tradeable edge was shown.

Follow-up (D5/E1, Dec 2026): an excess-over-buy-and-hold reward
experiment (1 seed × 200k) also collapsed to a constant policy —
gate failed, not scaled up (`results/ppo-15m-d5-2026-12/`). A
supervised signal probe on train+validation only (18 combinations,
purged walk-forward, test slice untouched) then found a small
short-horizon IC (~0.02–0.03) that does not survive the 0.30%
round-trip cost: no combination passed the pre-registered gate
(`results/signal-probe-2026-12/`). Conclusion: no exploitable
signal in these features after costs; RL on this feature set stops
pending new information sources. These are new results, not
changed numbers. (CI correction after Codex review of PR #37: the
probe's IC intervals now bootstrap the fold-mean IC the gate
thresholds instead of a pooled Spearman; intervals moved, mean
ICs and the NO-GO verdict did not.)

Follow-up (F1, Dec 2026): a range/mean-reversion event study (36
combinations, z-score extremes on 15m/1h/4h, train+validation only,
test slice untouched) found no reversal edge after costs: short
horizons lose about the 0.30% round-trip cost, and the only positive
long-horizon cells have CIs including 0 or negative excess over drift
(`results/range-event-study-2026-12/`). F2/F3 do not start. New
results, not changed numbers.

Follow-up (G1, Dec 2026): an exchange-style grid-bot backtest
(`python grid_bot.py --json-out results/grid-bot-2026-12/results.json`;
geometric 100 levels, range ×[0.7, 1.4], 50/50 start, 0.08% maker
fee, fills only on trade-through, 58 overlapping 114-day windows on
1m train+validation data, test slice untouched) found real grid
profit (median +4.80% per window, grid APR 15.4% next to total APR
34.4%) and a median window beating daily-rebalanced 50/50 on return
(+10.75% vs +8.59%) and Sharpe (1.44 vs 0.97) — but the grid wins
only 47% of windows, below the pre-declared 60% gate: in bull
windows it sells out at the range top and misses the move, and
inventory PnL, not grid profit, decides the total. Gate NO-GO;
nothing further on grids, no forward test
(`results/grid-bot-2026-12/`). New results, not changed numbers.

Follow-up (H1, Dec 2026): a band-rebalancer backtest
(`python band_rebalancer.py --json-out results/band-rebalancer-2026-12/results.json`;
50% BTC target, 2.5pp bands, 1h train+validation, test slice
untouched) found variant A effectively equal to daily-rebalanced
50/50 with 10x fewer trades (chained +383.80%, Sharpe 1.11, max DD
-48.86%) but failing the pre-declared gate narrowly (max DD limit
-45.98%, Sharpe vs buy-and-hold 1.12). Variant B with a daily
SMA-200 trend brake passed the gate (Sharpe 1.21, max DD -39.57%,
worst 114-day window -22.75% vs grid -46.34%) but was dropped by the
pre-registered B-vs-A rule: it beats A on Sharpe in only 32% of
365-day windows. No variant kept under the pre-registered rules
(`results/band-rebalancer-2026-12/`). New results, not changed
numbers.

Follow-up (H2/H3, Dec 2026): the owner then decided to run variant
B unchanged through the 2025 test slice and the 2026 holdout
(`python band_rebalancer.py --test-slice` / `--holdout`, each once,
holdout logged). Test slice 2025-02-07..2025-12-31: B -7.09%,
Sharpe -0.39, max DD -12.98% vs buy-and-hold -9.30% / -0.05 /
-32.02% — drawdown criterion holds, Sharpe criterion missed.
Holdout 2026-01-01..2026-11-30: B -5.53%, Sharpe -0.42, max DD
-12.37%, brake on 74.6% of the time, vs buy-and-hold -32.04% /
-0.72 / -39.53% — all three H1 gate criteria pass. Risk reduction,
not alpha: B lags badly in rallies. Forward test / live money are
the owner's decision, outside the repo
(`results/band-rebalancer-h2h3-2026-12/`). New results, not changed
numbers.

### Trainen met Docker (Unraid)

Heb je een thuisserver met veel cores (bijv. Unraid op een DL360), dan is
Docker de schoonste route: niets installeren op de host, training 's nachts
laten draaien, resultaten op een volume.

```bash
git clone https://github.com/CactusJC/AI-Trading-Project-Plan.git
cd AI-Trading-Project-Plan         # standaardbranch (feature-ai-trading-bot) bevat alle fixes
docker compose build               # eerste keer duurt even; image is enkele GB (torch)
PUID=99 PGID=100 docker compose run --rm train   # Unraid; defaults: 15m, seeds 0 1 2, 16 envs
```

Gebruik **niet** de oude branch `ppo-training-script`: die staat vóór de
fixes uit PR #17 en crasht bij het opzetten van de validatie-env.

- De eerste run downloadt de Binance-data naar `./data/cache` op de host;
  modellen, logs en config komen in `./runs`. Beide blijven bewaard als de
  container stopt.
- Argumenten achter het commando vervangen de defaults, bijv.
  `docker compose run --rm train --seeds 0 1 2 3 --n-envs 24 --timesteps 2000000`.
  Stem `--n-envs` af op het aantal cores dat je wilt inzetten; in
  `docker-compose.yml` staan uitcommentarieerde voorbeelden voor
  `cpus`/`cpuset`/`mem_limit`, en op Unraid kun je de container ook in de
  Docker-UI aan cores pinnen zodat je andere services er geen last van hebben.
- Evalueren kan met dezelfde image:
  `docker compose --profile eval run --rm evaluate --model runs/ppo/seed_0/best/best_model.zip`
- Geen GPU-reservering en geen netwerkpoorten: dit is puur CPU-batchwerk.
- Rechten: Docker maakt een ontbrekende `./data` of `./runs` aan als root.
  De container start daarom heel kort als root, maakt alleen die twee mappen
  eigendom van `PUID:PGID` en draait de training daarna als die gebruiker
  (nooit als root). Standaard is dat 1000:1000; op Unraid is appdata meestal
  `nobody:users`, dus zet `PUID=99 PGID=100`. Wissel je later van PUID, zet
  dan de eigenaar van bestaande bestanden in `./runs` zelf goed.
- Evaluatie en checkpoints: `--eval-freq` telt totale timesteps over alle
  parallelle envs (standaard elke 50k, dus ~20 validatie-evaluaties per
  1M-step-run). Het script waarschuwt als er minder dan 3 evaluaties passen.

## Holdout discipline (2026)

Development data is **2020-01-01 .. 2025-12-31**. The 2025 test slice has
already been looked at, so it is no longer a clean test. Everything from
**2026-01-01** on is a fresh holdout:

- Without an explicit `--holdout` flag, holdout data is never loaded: the
  data end is clamped to 2025-12-31 in the loader, even if you pass a later
  `--end`.
- `python evaluate_ppo.py --model <zip> --holdout` and
  `python evaluate_seeds.py --holdout` evaluate on 2026 bars
  up to the last complete month; `python walkforward.py --holdout` extends
  the walk-forward into 2026. A month Binance has not published yet (404)
  is skipped with a warning.
- Every holdout run is appended to `runs/holdout_log.jsonl` (timestamp,
  model/args, metrics) so peeking stays visible. Treat each look as spent:
  the more often you check the holdout, the less it proves. Logged
  metrics are holdout-only; anything spanning the dev folds too (the
  full walk-forward OOS curve and its Monte Carlo) is stored under a
  key that says `dev_plus_holdout`, and the Monte Carlo in the log is
  bootstrapped from the holdout slice only (`monte_carlo_holdout_only`,
  brief C4).

## Tests

```bash
python -m pytest tests/ -q   # no network needed
```

Covers the data parser/validator, no-lookahead execution, fee/slippage
accounting, metrics, Monte Carlo determinism, walk-forward fold
boundaries, parameter-selection isolation and OOS chaining, and the RL
env (feature causality/normalisation, cost accounting, reward correctness,
episode termination), and holdout discipline (dev/holdout
non-overlap, end clamping, unpublished-month 404, holdout logging).
RL env tests need only gymnasium+numpy+pandas, no
torch.
