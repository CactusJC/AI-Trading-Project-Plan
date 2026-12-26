# PPO 15m full-run results (Kaggle, 2026-12-26)

First real multi-seed PPO training run: 5 seeds × 1,000,000 timesteps,
15m interval, run on Kaggle (Save & Run All version 2,
https://www.kaggle.com/code/jeoffreycramer/notebooke0b3cf579e) on
2026-12-26. Each seed was trained and evaluated separately; after every
seed its summary JSON was committed to this directory
(`seed_<seed>.json`). No holdout data was used, and no model files are
in git.

- Code commit trained: `3871017242f436974aa92e361cbc125fb1c9c00b`
- Test slice: 31,542 bars (15m), same aligned slice for every seed and
  both baselines, identical costs (10 bps fee + 5 bps slippage per fill).
- Exact command per seed (seed number varies):

  ```bash
  train_ppo.py --interval 15m --seeds <seed> --timesteps 1000000 --n-envs 4 --out-dir /kaggle/working/runs --cache-dir /kaggle/working/data/cache
  ```

- Evaluation: after each seed the notebook loaded that seed's best model
  (`/kaggle/working/runs/seed_<seed>/best/best_model.zip`, not in git) and
  evaluated it in-process via `evaluate_ppo.evaluate_model()` on the
  aligned 2025 test slice, which also produced the EMA 20/50 and
  buy-and-hold baselines over the same bars. After all 5 seeds the
  notebook also ran:

  ```bash
  evaluate_seeds.py --runs-dir /kaggle/working/runs --interval 15m --cache-dir /kaggle/working/data/cache
  ```

  (no `--holdout` in either step).

## Results

| Seed | Train time | Return | Sharpe | Max drawdown | Trades |
|---:|---:|---:|---:|---:|---:|
| 0 | 1009.4 s | -9.44% | -0.041 | 35.76% | 2 |
| 1 | 1004.4 s | -0.05% | 0.205 | 35.76% | 1 |
| 2 | 1001.7 s | -9.35% | -0.039 | 35.76% | 3 |
| 3 | 1004.5 s | 0.00% | 0.000 | 0.00% | 0 |
| 4 | 1007.5 s | -9.13% | -0.034 | 35.76% | 5 |
| **Median** | — | **-9.13%** | **-0.034** | — | — |
| EMA 20/50 | — | -58.35% | -3.190 | 58.64% | 317 |
| Buy & hold | — | -9.64% | -0.047 | 35.76% | 1 |

Total training time: 5,027.5 s (~84 minutes) for all 5 seeds.

## Verdict (brief D1, re-judged; originally C3)

**Degenerate (constant policy)** — re-judged under the D1 rule
without retraining. This file originally reported "edge" under the
C3 rule, which compared only against EMA 20/50; all numbers above
are unchanged, only the verdict rule was fixed. EMA 20/50 is a
strawman on 15m: 317 round trips at ~0.30% cost lose ~61% to costs
alone, so any barely-trading policy beats it. Every seed made 0–5
trades, so every seed is a constant policy under D1 (exposure_pct
was not recorded in these pre-D1 JSONs, so that check cannot be
applied retroactively — the trade count alone decides). No seed
beat cash (0%) and buy-and-hold (-9.64%) on both return and Sharpe,
so there is no edge under D1 either way.

## Honest interpretation

Read the verdict narrowly. The agents barely traded (0–5 trades on the
test slice): three seeds ended close to buy-and-hold (-9.64%) with the
identical 35.76% max drawdown, one seed stayed flat the whole slice
(0 trades, 0.00%), and one made a single trade (-0.05%). Beating EMA was
therefore mostly *not doing what EMA 20/50 did* — EMA churned 317 trades
into a -58.35% loss on this slice — rather than evidence of profitable
trading. No seed made money in absolute terms except by staying flat.
This says the PPO policy learned to avoid the EMA baseline's failure
mode on this test slice; it does not show a tradeable edge, and the
2026 holdout remains untouched.
