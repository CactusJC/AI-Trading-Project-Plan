# E1 supervised signal probe (2026-12-27)

Do the PPO observation features (rl.features v2, no agent-state
features) predict forward returns at all? Dev data only, first 85%
(train+validation, through 2025-02-06); the 2025 test slice and the
2026 holdout were not touched.

- Command: `python signal_probe.py --cache-dir <cache> --json-out results/signal-probe-2026-12/results.json`
- Base commit: `91369f7` (PR #36 merge); probe code in this PR.
- 5 purged walk-forward folds per combination (purge = h bars),
  ridge + HistGradientBoosting, fixed settings.
- **18 combinations tried** (multiple testing: one marginal pass
  among 18 would not be a finding).
- Gate "signal": mean IC > 0.02, IC > 0 in ≥75% of folds, block-
  bootstrap 95% CI excluding 0, AND cost-aware long/cash rule
  (predicted h-bar return > 0.30% round-trip cost, hold ≥ h bars)
  beating both buy-and-hold and cash on return and Sharpe in a
  majority of folds.

| Interval | h | Model | Mean IC | 95% CI | IC>0 folds | Rule beats both | Gate |
|---|---:|---|---:|---|---:|---:|---|
| 15m | 1 | ridge | 0.0244 | [+0.0173,+0.0311] | 100% | 0% | – |
| 15m | 1 | hgb | 0.0299 | [+0.0198,+0.0332] | 100% | 0% | – |
| 15m | 4 | ridge | 0.0304 | [+0.0204,+0.0407] | 100% | 0% | – |
| 15m | 4 | hgb | 0.0206 | [+0.0062,+0.0250] | 100% | 0% | – |
| 15m | 16 | ridge | 0.0029 | [-0.0146,+0.0249] | 40% | 20% | – |
| 15m | 16 | hgb | 0.0016 | [-0.0096,+0.0216] | 60% | 0% | – |
| 15m | 96 | ridge | -0.0089 | [-0.0326,+0.0216] | 40% | 0% | – |
| 15m | 96 | hgb | -0.0121 | [-0.0341,+0.0093] | 40% | 0% | – |
| 1h | 1 | ridge | 0.0263 | [+0.0131,+0.0402] | 100% | 0% | – |
| 1h | 1 | hgb | 0.0267 | [-0.0092,+0.0193] | 100% | 0% | – |
| 1h | 4 | ridge | 0.0092 | [-0.0082,+0.0314] | 80% | 0% | – |
| 1h | 4 | hgb | 0.0043 | [-0.0238,+0.0158] | 60% | 0% | – |
| 1h | 24 | ridge | 0.0047 | [-0.0302,+0.0513] | 80% | 0% | – |
| 1h | 24 | hgb | -0.0083 | [-0.0486,+0.0120] | 20% | 0% | – |
| 4h | 1 | ridge | 0.0233 | [-0.0049,+0.0491] | 100% | 0% | – |
| 4h | 1 | hgb | 0.0360 | [+0.0077,+0.0622] | 100% | 0% | – |
| 4h | 6 | ridge | -0.0083 | [-0.0566,+0.0431] | 60% | 20% | – |
| 4h | 6 | hgb | 0.0463 | [+0.0031,+0.0854] | 80% | 20% | – |

Per-fold IC, hit rate, rule return/Sharpe/exposure/trades and
buy-and-hold per fold: `results.json` in this directory.

## Verdict: NO-GO

No combination passes the gate. There is a small, consistent
short-horizon IC (~0.02–0.03 at h=1–4 on 15m/1h, CI excluding 0),
but it does not survive costs: the cost-aware rule beats both
buy-and-hold and cash in 0% of folds at those horizons (predicted
returns rarely clear the 0.30% round-trip threshold, so the rule
mostly sits in cash and loses to buy-and-hold in rising folds).
Longer horizons (16–96 bars) show no IC.

Conclusion per AGENTS.md E1: **no exploitable signal in these
features after costs**. RL work on this feature set stops; E2 does
not start.

## Proposal for new information sources (owner decides)

1. **Funding rates / open interest** (perpetual futures): crowding
   and leverage extremes are not in OHLCV features and have a
   plausible mechanism at 4h–1d horizons.
2. **Volume structure**: taker buy/sell imbalance, trade-size
   distribution, CVD divergence — Binance klines carry taker-buy
   volume already, unused so far.
3. **Cross-asset / regime context**: BTC dominance, ETH/BTC ratio,
   realised-vol regime as a gating feature rather than a signal.
4. **Order-book / liquidation data**: richer but heavier to collect
   historically without lookahead; only if 1–3 show promise.

Each would enter through the same E1-style probe and gate before
any RL compute is spent on it.
