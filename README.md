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
use. No live trading and no real orders are involved.

### How the backtest stays honest

- Signals use only data up to bar *t*'s close; orders execute at bar
  *t+1*'s **open** — no lookahead bias.
- Every fill pays fees (default 10 bps/side) and adverse slippage
  (default 5 bps).
- Results are always shown next to a buy-and-hold benchmark with the same
  costs, with return, CAGR, Sharpe, max drawdown, trade count and win rate.
- Monte Carlo uses a **block bootstrap** of strategy returns (blocks keep
  volatility clustering intact), with a fixed seed for reproducibility. It
  reports final-equity and drawdown percentiles, probability of loss and
  probability of a >50% drawdown ("ruin").

### Example results (BTCUSDT 1d, 2020-01-01 – 2025-12-31, 2,192 bars)

EMA 20/50 crossover, 10,000 starting balance, 10 bps fee + 5 bps slippage:

| | Strategy | Buy & hold |
|---|---|---|
| Final equity | 94,804 (+848%) | 121,356 (+1,114%) |
| CAGR | +45.4% | +51.5% |
| Sharpe | 1.07 | 0.99 |
| Max drawdown | −51.8% | −76.6% |
| Trades / win rate | 17 / 47% | 1 / — |

Monte Carlo (2,000 block-bootstrap simulations, block size 20, seed 42):
median final equity 91,984; 5th–95th percentile 14,500 – 702,298;
probability of loss 2.4%; probability of a >50% drawdown 46.6%.

Read that carefully: over this strongly rising period the strategy
**underperformed simply holding Bitcoin**, in exchange for a smaller (but
still brutal) drawdown. Parameter choice matters a lot (EMA 10/30 ended at
132,141; EMA 50/200 at 115,512), which is exactly why single backtests
should not be trusted without out-of-sample testing.

## Walk-forward / out-of-sample testing

```bash
python walkforward.py                        # BTCUSDT 1d, 2020-2025
python walkforward.py --train-bars 730 --test-bars 182 --plot wf.png
```

Rolling folds of 2 years train / ~6 months test. In each fold the EMA
parameters are chosen from a small grid (fast 5/10/20/30 × slow
30/50/100/200) by train Sharpe **only**, then judged on the following test
window. Warm-up bars before each test window only feed the indicator; no
warm-up trades are counted. Test windows are chained into one
out-of-sample (OOS) equity curve, compared with buy-and-hold over the same
windows.

### Walk-forward results (BTCUSDT 1d, OOS 2021-12-31 – 2025-12-31)

| Test window | Chosen EMA | Strategy | Buy & hold |
|---|---|---|---|
| 2022 H1 | 10/30 | −26.6% | −57.8% |
| 2022 H2 | 5/100 | +0.0% (flat) | −16.8% |
| 2023 H1 | 20/200 | +33.9% | +82.5% |
| 2023 H2 | 30/200 | +24.9% | +39.4% |
| 2024 H1 | 30/200 | +44.5% | +44.5% |
| 2024 H2 | 10/200 | +6.3% | +54.8% |
| 2025 H1 | 10/30 | +6.0% | +11.3% |
| 2025 H2 | 10/30 | −5.5% | −18.7% |

Chained OOS: **10,000 → 18,911 (+89.1%)**, Sharpe 0.62, max drawdown
−43.4%, 18 trades, 33% win rate — versus buy-and-hold **18,105 (+81.1%)**,
Sharpe 0.56, max drawdown −67.0% over the same windows.

Honest interpretation:

- The OOS edge is small and comes almost entirely from *avoiding* the 2022
  bear market. In rising windows the strategy consistently lagged
  buy-and-hold (it sits out part of every rally).
- Parameters changed in 5 of 8 fold transitions (5 distinct pairs) — the
  "optimal" EMA is unstable, a classic overfitting signal. Train Sharpe
  ratios up to 2.0 collapsed to 0.62 out-of-sample.
- Re-optimising barely helped: fixed EMA 20/50 over the same OOS windows
  ended at 17,997 (+80.0%, Sharpe 0.59, max drawdown −42.3%). Most of the
  value is "trend filter + sit out crashes", not parameter tuning.
- Compare with the in-sample 2020–2025 run above (+848%): that number
  includes the 2020–2021 bull market the walk-forward never got to trade
  out-of-sample, and parameters effectively chosen with hindsight. The OOS
  +89% over four years is the more believable figure — and it still comes
  with a −43% drawdown.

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
python train_ppo.py --seeds 0 1 2 --n-envs 8          # always train several seeds
python evaluate_ppo.py --model runs/ppo/seed_0/best/best_model.zip
```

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

The original agent (`trading_ai_project/env/gym_env.py`, `train_agent.py`,
`evaluate_agent.py`, `backtest.py`) is kept for reference; its
unnormalised observations, raw-currency reward, negligible slippage and
TA-Lib dependency are why the new env exists.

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
- `python evaluate_ppo.py --model <zip> --holdout` evaluates on 2026 bars
  up to the last complete month; `python walkforward.py --holdout` extends
  the walk-forward into 2026. A month Binance has not published yet (404)
  is skipped with a warning.
- Every holdout run is appended to `runs/holdout_log.jsonl` (timestamp,
  model/args, metrics) so peeking stays visible. Treat each look as spent:
  the more often you check the holdout, the less it proves.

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
