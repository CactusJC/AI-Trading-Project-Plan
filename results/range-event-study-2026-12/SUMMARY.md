# F1 range / mean-reversion event study (2026-12-27)

Does the E1 short-horizon reversal concentrate in extremes enough to
beat costs? Dev data only, first 85% (train+validation, through
2025-02-06); the 2025 test slice and 2026 holdout were not touched.

- Command: `python range_event_study.py --cache-dir <cache> --json-out results/range-event-study-2026-12/results.json`
- Base commit: `798454f` (PR #39 merge); study code in this PR.
- Event: z=(close-SMA_20)/std_20 crosses below -k, k in {2, 2.5, 3},
  first bar only, entry open t+1, outcome log return to close t+h
  minus 0.30% round-trip cost, h in {4, 16, 48, 96}. Excess is over
  the unconditional forward return over the same h and folds. Events
  within h bars of a previous counted event are merged. Same 5 folds
  as E1; CI is a calendar-month block bootstrap (events cluster).
- **36 combinations tried** (3 intervals x 3 k x 4 h; one marginal
  pass among 36 would not be a finding).
- Gate "reversal edge": mean net > 0 AND mean excess > 0, 95% CI of
  net excluding 0, net positive in >= 4 of 5 folds, >= 30 events and
  >= 5 per fold, AND a neighbouring combination (adjacent k or h,
  same interval) also positive (mean net > 0).

| Interval | k | h | Events | Mean net % | Excess % | CI95 net % | Pos folds | Min/fold | Gate |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| 15m | 2.0 | 4 | 2140 | -0.304 | -0.011 | [-0.336,-0.275] | 0/5 | 416 | – |
| 15m | 2.0 | 16 | 1663 | -0.252 | +0.022 | [-0.299,-0.206] | 0/5 | 318 | – |
| 15m | 2.0 | 48 | 1063 | -0.176 | +0.043 | [-0.257,-0.090] | 0/5 | 204 | – |
| 15m | 2.0 | 96 | 673 | -0.169 | -0.039 | [-0.330,+0.002] | 1/5 | 131 | – |
| 15m | 2.5 | 4 | 1120 | -0.293 | -0.000 | [-0.340,-0.249] | 0/5 | 200 | – |
| 15m | 2.5 | 16 | 1010 | -0.255 | +0.019 | [-0.316,-0.194] | 0/5 | 183 | – |
| 15m | 2.5 | 48 | 750 | -0.167 | +0.052 | [-0.272,-0.056] | 0/5 | 137 | – |
| 15m | 2.5 | 96 | 520 | -0.142 | -0.012 | [-0.326,+0.037] | 2/5 | 95 | – |
| 15m | 3.0 | 4 | 438 | -0.300 | -0.006 | [-0.382,-0.224] | 0/5 | 65 | – |
| 15m | 3.0 | 16 | 424 | -0.274 | -0.000 | [-0.376,-0.165] | 0/5 | 63 | – |
| 15m | 3.0 | 48 | 372 | -0.244 | -0.024 | [-0.363,-0.109] | 0/5 | 56 | – |
| 15m | 3.0 | 96 | 293 | -0.345 | -0.215 | [-0.617,-0.064] | 0/5 | 45 | – |
| 1h | 2.0 | 4 | 537 | -0.300 | -0.028 | [-0.386,-0.214] | 0/5 | 103 | – |
| 1h | 2.0 | 16 | 425 | -0.196 | -0.012 | [-0.346,-0.057] | 0/5 | 81 | – |
| 1h | 2.0 | 48 | 273 | +0.151 | +0.106 | [-0.240,+0.525] | 4/5 | 52 | – |
| 1h | 2.0 | 96 | 167 | +0.705 | +0.325 | [-0.157,+1.619] | 5/5 | 32 | – |
| 1h | 2.5 | 4 | 317 | -0.307 | -0.035 | [-0.405,-0.203] | 0/5 | 58 | – |
| 1h | 2.5 | 16 | 288 | -0.171 | +0.012 | [-0.371,+0.044] | 2/5 | 53 | – |
| 1h | 2.5 | 48 | 202 | -0.015 | -0.059 | [-0.493,+0.503] | 3/5 | 36 | – |
| 1h | 2.5 | 96 | 136 | +0.539 | +0.159 | [-0.406,+1.600] | 4/5 | 25 | – |
| 1h | 3.0 | 4 | 155 | -0.302 | -0.030 | [-0.433,-0.145] | 0/5 | 27 | – |
| 1h | 3.0 | 16 | 150 | -0.168 | +0.016 | [-0.490,+0.186] | 2/5 | 27 | – |
| 1h | 3.0 | 48 | 124 | +0.018 | -0.027 | [-0.524,+0.600] | 3/5 | 21 | – |
| 1h | 3.0 | 96 | 100 | +0.557 | +0.177 | [-0.726,+1.906] | 3/5 | 16 | – |
| 4h | 2.0 | 4 | 131 | -0.530 | -0.327 | [-0.931,-0.186] | 1/5 | 23 | – |
| 4h | 2.0 | 16 | 97 | -0.208 | -0.295 | [-0.952,+0.477] | 2/5 | 18 | – |
| 4h | 2.0 | 48 | 61 | +0.074 | -0.868 | [-1.351,+1.488] | 2/5 | 11 | – |
| 4h | 2.0 | 96 | 38 | +2.094 | -0.384 | [-0.887,+5.293] | 3/5 | 7 | – |
| 4h | 2.5 | 4 | 82 | -0.428 | -0.226 | [-0.929,+0.058] | 1/5 | 15 | – |
| 4h | 2.5 | 16 | 70 | -0.150 | -0.237 | [-0.802,+0.581] | 3/5 | 13 | – |
| 4h | 2.5 | 48 | 48 | +0.433 | -0.508 | [-1.528,+2.248] | 3/5 | 8 | – |
| 4h | 2.5 | 96 | 32 | +2.187 | -0.291 | [-0.825,+5.498] | 4/5 | 6 | – |
| 4h | 3.0 | 4 | 37 | -0.585 | -0.383 | [-1.202,+0.000] | 0/5 | 4 | – |
| 4h | 3.0 | 16 | 35 | +0.339 | +0.252 | [-0.967,+1.627] | 3/5 | 4 | – |
| 4h | 3.0 | 48 | 27 | +0.735 | -0.207 | [-1.659,+2.798] | 5/5 | 3 | – |
| 4h | 3.0 | 96 | 20 | +1.695 | -0.783 | [-2.050,+5.916] | 3/5 | 3 | – |

## Verdict: NO-GO

No combination passes. Short horizons lose almost exactly the
round-trip cost at every interval (15m/1h h=4: mean net about
-0.30%, excess about 0), so the reversal does not concentrate enough
in z-score extremes to clear costs. The only positive cells are long
horizons (1h h=96: +0.71% net, +0.33% excess, 167 events, 5/5 folds
positive, neighbours positive -- but CI [-0.16,+1.62] includes 0;
4h h=96 cells are drift, excess negative). Per AGENTS.md F1:
conclusion "no reversal edge after costs at these extremes"; F2/F3
do not start.

Descriptive breakdowns (weekend vs weekday, below/above daily
SMA 200) are in results.json; they were not separate gates and no
cell was selected on them.
