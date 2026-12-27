# PPO D5 experiment + D4 diagnosis (Kaggle, 2026-12-26/27)

One seed × 200k timesteps, 15m, excess-over-buy-and-hold reward,
ent_coef 0.02 (brief D5). **Gate failed, not scaled up:** exposure
did not vary, so per the pre-registered gate no further seeds or
timesteps were run.

- Code commit: `ad0ba4c18982cad303a81a6e1650ee37ca3f2429`
  (branch `d4-d5-excess-reward`, merged in #35)
- Exact command:
  `train_ppo.py --interval 15m --seeds 0 --timesteps 200000 --n-envs 4 --reward excess --ent-coef 0.02 --eval-freq 25000 --out-dir /kaggle/working/runs-d5 --cache-dir /kaggle/working/data/cache`
- Evaluation: best model
  (`/kaggle/working/runs-d5/seed_0/best/best_model.zip`, not in git)
  via `evaluate_seeds.py`/`evaluate_ppo.evaluate_model()` on the 2025
  test slice; diagnosis via `diagnose_collapse.py --with-exposure`.
  Full record: `seed_0.json` in this directory.

## Result (best model = 25k checkpoint)

| | Return | Sharpe | Max DD | Trades | Exposure |
|---|---:|---:|---:|---:|---:|
| PPO excess | -9.57% | -0.052 | 35.76% | 1 | 95.7% |
| Buy & hold | -9.64% | -0.047 | 35.76% | 1 | ~100% |
| EMA 20/50 | -58.35% | -3.190 | 58.64% | 317 | — |

Gate (exposure 5–95% and ≥10 trades): **failed** — 95.7% exposure,
1 trade, constant policy.

## D4 diagnosis

- Validation mean reward best at the first evaluation (25k:
  -0.014), then collapsed to -0.388 (50k–100k), brief recovery at
  125k (-0.032), back to -0.388 through 200k. Longer training made
  it worse.
- Entropy loss rose from -0.686 (16k steps) to -0.065 (200k): the
  policy kept getting more deterministic despite ent_coef 0.02.
- Checkpoint exposure flipped between constants: 25k → 98.9%
  validation / 95.7% test, 50k–100k → 0%, 125k → 95.5% / 82.6%,
  150k–200k → 0%. Never a varying exposure.

Excess reward did not fix the collapse; it moved it from "always
cash" to alternating all-in/all-out. That motivated the E-series
signal probe: first establish whether these features predict
returns at all.
