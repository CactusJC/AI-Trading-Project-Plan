# H2/H3 band rebalancer variant B (2026-12-27)

Owner decision (2026-12-27): proceed with variant B (trend brake)
through H2 and H3 despite B being dropped by the H1 B-vs-A rule
(B passed the H1 gate; it beat A on Sharpe in only 32% of 365-day
windows). No parameters were changed: target 50% BTC, 20% while
the daily close is below the daily SMA 200, 2.5pp bands, 1h bars,
weights checked at each close, fills at the next open, spot, maker
fee 0.08%, no slippage. Initial position at the first open of each
slice; final equity marked at the last close, no liquidation fee,
all variants and benchmarks alike. Daily bars from 2017-08 are SMA
input only (causal) and never count in any metric. Each slice was
run once; no changes afterwards.

- H2 command: `python band_rebalancer.py --test-slice --json-out results/band-rebalancer-h2h3-2026-12/h2_test_slice.json`
- H3 command: `python band_rebalancer.py --holdout --json-out results/band-rebalancer-h2h3-2026-12/h3_holdout.json`
  (appended to `runs/holdout_log.jsonl`; copy in this directory)
- Base commit: `0996276` (PR #45 merge, H1); evaluation code in
  this PR. 365-day windows do not fit either slice, so windows are
  monthly-start 114-day windows inside the slice, as in H1. The G1
  grid has no windows in these slices and is not a benchmark here.

## H2 — 2025 test slice (2025-02-07..2025-12-31, 7,872 bars)

| Variant | Return % | CAGR % | Sharpe | Max DD % | Under water (d) | Trades | Turnover ×cap | Fees | Avg BTC w % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B brake (29.6% of time at 20%) | -7.09 | -7.86 | -0.39 | -12.98 | 139 | 23 | 5.3 | 43 | 41.1 |
| Buy-and-hold | -9.30 | -10.29 | -0.05 | -32.02 | 86 | 1 | 1.0 | 8 | 100.0 |
| Cash | +0.00 | +0.00 | 0.00 | +0.00 | 0 | 0 | 0.0 | 0 | 0.0 |
| 50/50 daily | -3.01 | -3.34 | -0.06 | -17.27 | 86 | 328 | 1.8 | 14 | 50.0 |
| 50/50 never | -4.65 | -5.16 | -0.15 | -18.04 | 86 | 1 | 0.5 | 4 | 51.1 |

114-day windows (7, median / worst return): B +2.29 / -9.68,
buy-and-hold +7.62 / -26.86, 50/50 daily +4.06 / -14.01,
50/50 never +3.81 / -13.43. Median 114d Sharpe: B 0.46,
buy-and-hold 0.95.

H2 verdict: does not contradict H1's drawdown claim — B's max DD
(-12.98%) is 41% of buy-and-hold's (-32.02%), inside the H1 gate's
60% limit, worst 114-day window -9.68% is far better than the
grid's -46.34%, and B lost less than buy-and-hold. It does miss
the H1 Sharpe criterion (-0.39 vs -0.05) in this down slice, and
plain 50/50 variants lost less than B here: the brake was drag in
2025's rallies. Not clearly worse than buy-and-hold on Sharpe and
drawdown together, so H3 proceeded.

## H3 — 2026 holdout (2026-01-01..2026-11-30, 8,016 bars)

Last complete month is 2026-11; December 2026 is not in the
monthly archive yet, so the Nov–Dec drop is only partly included.

| Variant | Return % | CAGR % | Sharpe | Max DD % | Under water (d) | Trades | Turnover ×cap | Fees | Avg BTC w % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B brake (74.6% of time at 20%) | -5.53 | -6.03 | -0.42 | -12.37 | 218 | 8 | 0.9 | 7 | 27.7 |
| Buy-and-hold | -32.04 | -34.43 | -0.72 | -39.53 | 320 | 1 | 1.0 | 8 | 100.0 |
| Cash | +0.00 | +0.00 | 0.00 | +0.00 | 0 | 0 | 0.0 | 0 | 0.0 |
| 50/50 daily | -15.74 | -17.06 | -0.72 | -21.15 | 320 | 334 | 1.7 | 14 | 50.0 |
| 50/50 never | -16.02 | -17.37 | -0.84 | -20.75 | 320 | 1 | 0.5 | 4 | 45.4 |

114-day windows (8, median / worst return): B +0.53 / -2.19,
buy-and-hold -2.26 / -11.72, 50/50 daily -0.30 / -4.94,
50/50 never -1.13 / -5.86. Median 114d Sharpe: B 0.17,
buy-and-hold 0.08.

H3 verdict: B passes all three H1 gate criteria on the holdout —
max DD -12.37% is 31% of buy-and-hold's -39.53% (limit 60%),
Sharpe -0.42 beats buy-and-hold's -0.72, worst 114-day window
-2.19%. The brake was on 74.6% of the time and did exactly its
job in the 2026 drop: B lost about a sixth of buy-and-hold's loss
and a third of plain 50/50's.

## Conclusion

Across H1–H3, variant B consistently cuts drawdown to roughly a
third to a half of buy-and-hold's and beats buy-and-hold on Sharpe
in the chained H1 run and the holdout, missing it only in the
2025 test slice. The cost is return drag in rallies (2025 windows,
H1 chained +299% vs buy-and-hold +1,241%). This is a risk-reduction
mechanism, not an alpha source. H4/H5 (forward test, live money)
are the owner's decision, outside the repo; no order code.
