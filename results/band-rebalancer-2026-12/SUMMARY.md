# H1 band rebalancer (2026-12-27)

Does a constant-weight portfolio rebalanced on bands — a grid
without a range — cut drawdown enough versus buy-and-hold, and does
one fixed trend brake help? 1h Binance BTCUSDT, dev train+validation
only (2020-01-01..2025-02-06, 44,705 bars, 0.069% missing); daily
bars from 2017-08-17 are SMA warm-up only. The 2025 test slice and
2026 holdout were not loaded.

- Command: `python band_rebalancer.py --json-out results/band-rebalancer-2026-12/results.json`
- Base commit: `b0a0d76` (PR #44 merge); study code in this PR.
- Execution: weights checked at each 1h close, trades at the next
  open, spot, maker fee 0.08%, no slippage. Initial position at the
  first open; final equity marked at the last close, no liquidation
  fee, all variants and benchmarks alike.
- A: target 50% BTC, rebalance to target beyond 2.5pp deviation.
  B: as A, target 20% while the daily close is below the daily
  SMA 200 (known at the 23:00 bar close, trade at the next open).
  Sensitivity rows: band 5pp; costs 0.10% + 0.05% slippage.
- Benchmarks, same costs: buy-and-hold, cash, 50/50 rebalanced
  daily, 50/50 never rebalanced, G1 base grid per 114-day window
  (reused from `results/grid-bot-2026-12/`).
- Evaluation: chained run 2020-01-01..2025-02-06; the same 58
  monthly-start 114-day windows as G1; 50 overlapping 365-day
  windows with monthly starts.

## Chained run

| Variant | Return % | CAGR % | Sharpe | Max DD % | Under water (d) | Trades | Turnover ×cap | Fees | Avg BTC w % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A band 2.5pp | +383.80 | +36.17 | 1.11 | -48.86 | 840 | 182 | 12.7 | 102 | 50.2 |
| B brake (37.5% of time at 20%) | +299.49 | +31.15 | 1.21 | -39.57 | 1034 | 176 | 34.6 | 277 | 38.9 |
| A band 5pp (sens.) | +387.08 | +36.35 | 1.11 | -48.20 | 840 | 51 | 7.0 | 56 | 50.4 |
| A costs 0.15% (sens.) | +381.89 | +36.06 | 1.11 | -48.90 | 840 | 182 | 12.7 | 190 | 50.2 |
| Buy-and-hold | +1240.85 | +66.25 | 1.12 | -76.63 | 846 | 1 | 1.0 | 8 | 100.0 |
| Cash | +0.00 | +0.00 | 0.00 | +0.00 | 0 | 0 | 0.0 | 0 | 0.0 |
| 50/50 daily | +379.13 | +35.91 | 1.11 | -48.85 | 840 | 1864 | 27.8 | 222 | 50.0 |
| 50/50 never | +620.42 | +47.21 | 1.02 | -69.24 | 846 | 1 | 0.5 | 4 | 78.8 |

## Windows (median [q1, q3], worst)

| Variant | 114d return % | 114d worst % | 114d Sharpe | 365d return % | 365d worst % | 365d Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| A band 2.5pp | +8.47 [-4.18, +26.70] | -30.52 | 0.95 | +47.33 [-5.19, +67.81] | -42.63 | 1.69 |
| B brake | +5.16 [-3.76, +21.27] | -22.75 | 0.67 | +41.20 [-2.11, +58.08] | -26.28 | 1.55 |
| Buy-and-hold | +13.97 [-10.10, +55.93] | -53.73 | 0.98 | +104.33 [-20.46, +166.71] | -69.89 | 1.70 |
| 50/50 daily | +8.59 [-4.40, +26.48] | -30.52 | 0.97 | +47.11 [-5.38, +67.63] | -42.09 | 1.69 |
| 50/50 never | +6.98 [-5.05, +27.97] | -26.86 | 0.77 | +52.17 [-10.23, +83.36] | -34.94 | 1.52 |
| G1 grid base | +10.75 [-1.31, +13.53] | -46.34 | 1.44 | – | – | – |

Full per-window tables in `results.json`.

## Gate

Per variant: chained max DD ≤ 60% of buy-and-hold's
(≤ 45.98%), chained Sharpe ≥ buy-and-hold's (1.12), worst 114-day
window better than the grid's -46.34%.

- **A fails, narrowly on both chained criteria:** max DD -48.86%
  (limit -45.98%), Sharpe 1.11 vs 1.12; worst window -30.52% passes.
  A is effectively the daily 50/50 with 10× fewer trades — the band
  mechanism works, but half-weight BTC still halves a -77% drawdown
  only to -49%, not to 60% of it.
- **B passes all three:** max DD -39.57%, Sharpe 1.21, worst window
  -22.75%. But B is only kept if it also beats A on Sharpe and max
  DD in the chained run (yes: 1.21 vs 1.11, -39.57% vs -48.86%) AND
  in a majority of 365-day windows. There it wins max DD in 84% of
  windows but Sharpe in only **32%** — in most single years the
  brake is just drag; it earns its keep in the one chained bear
  market. **B is therefore dropped by the pre-registered rule.**
- Sensitivity rows change nothing: 5pp band and 0.15% costs land
  within noise of A. Never-rebalanced 50/50 beats A on chained
  return (+620% vs +384%) because its BTC weight drifts to ~79%
  average in a bull-dominated sample — that is exposure, not
  rebalancing alpha; its Sharpe (1.02) and max DD (-69.24%) are
  worse.

Conclusion per AGENTS.md: no variant is kept (A fails the gate, B
passes the gate but fails the B-vs-A rule), so H2/H3 do not start
and the test slice and holdout stay untouched. The honest summary:
band rebalancing is a cheap, range-free way to hold half-weight BTC
(182 trades in 5 years, fees ~1% of capital), and the brake cuts
the worst drawdown materially, but neither clears the bar set in
advance.
