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
python -m pytest tests/test_backtesting.py -q   # no network needed
```

Covers the data parser/validator, no-lookahead execution, fee/slippage
accounting, metrics and Monte Carlo determinism.
