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

## RL agent (existing)

The original PPO agent lives in `trading_ai_project/env/gym_env.py` with
training/evaluation scripts at the repo root:

```bash
pip install -r requirements.txt   # heavy: torch, stable-baselines3, TA-Lib
python train_agent.py
python evaluate_agent.py
python backtest.py                # random-action smoke test of the env
```

Known limitations of the RL path: observations are unnormalised, the reward
is raw currency change, slippage scales with shares² (negligible at these
sizes), and the bundled daily dataset is old on-chain data. The backtesting
package above is the recommended way to evaluate any strategy — including a
future RL policy — before trusting it.

## Tests

```bash
python -m pytest tests/ -q   # no network needed
```

Covers the data parser/validator, no-lookahead execution, fee/slippage
accounting, metrics, Monte Carlo determinism, and walk-forward fold
boundaries, parameter-selection isolation and OOS chaining.
