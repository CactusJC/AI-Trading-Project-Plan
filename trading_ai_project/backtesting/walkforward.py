"""Rolling walk-forward / out-of-sample evaluation of the EMA crossover.

The point of walk-forward testing is to measure what the strategy would
have done with parameters chosen *without* seeing the future:

- Split the series into rolling folds: a train window followed by a test
  window, then step forward by one test window and repeat.
- In each train window, pick the EMA parameter pair with the best Sharpe
  ratio from a small grid. Only train data may influence that choice.
- Evaluate the chosen parameters on the following test window only.
  Up to 3*slow bars before each train/test window serve purely as
  indicator warm-up (an EMA seeded only `slow` bars back still carries
  ~13.5% seed weight; after 3*slow bars it is ~e**-6, negligible).
  The signal is forced flat during warm-up, so no warm-up trade is
  counted, but a position may open at the first window bar's open based
  on the last warm-up bar's signal (exactly like live trading would).
  Bars before the first train window (``history_bars`` of them, e.g.
  pre-2020 daily history) feed the indicator only and never count in
  any metric, trade or Sharpe.
- Eligibility (brief C1): a grid candidate may only compete in a fold
  if it has full warm-up history before that fold's train window, so
  every competing candidate is active over the entire train window and
  Sharpe ratios are compared over identical active windows. Without
  this, a slow candidate that stays flat through warm-up gets Sharpe
  0 by definition and can win whenever every active candidate is
  negative. Excluded candidates are reported per fold.
- Chain the test windows together into one out-of-sample equity curve
  and compare it with buy-and-hold over the same test windows.
- Fold-end positions are NOT carried across folds: any position still
  open at a fold's last bar is closed at that bar's close, paying fee +
  slippage (the engine's end-of-run exit), and the next fold starts
  flat, paying entry costs again if its signal is long. Buy-and-hold
  pays the same fold-end exit + re-entry, so the comparison stays fair.
  This costs one extra round trip per fold boundary where a position
  is open, in exchange for folds that are independent and chainable.
  Note it is not guaranteed conservative: closing at the fold-end
  close and reopening at the next fold's first open also skips the
  close-to-open move between folds, which helps when that gap is down
  and hurts when it is up.

If the in-sample optimum keeps changing from fold to fold, or the
out-of-sample result collapses versus the in-sample backtest, that is
the classic signature of overfitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .engine import (
    BacktestResult,
    ema_crossover_signal,
    ema_warmup_bars,
    run_backtest,
)
from .metrics import summarise
from .montecarlo import MonteCarloResult, block_bootstrap

DEFAULT_FAST_GRID = (5, 10, 20, 30)
DEFAULT_SLOW_GRID = (30, 50, 100, 200)


@dataclass
class Fold:
    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    fast: int
    slow: int
    train_sharpe: float
    strategy: dict          # summarise() of the test window
    benchmark: dict         # summarise() of buy-and-hold, same window
    equity: pd.Series       # test-window equity, starts at initial_balance
    benchmark_equity: pd.Series
    trades: list = field(default_factory=list)
    # Grid candidates excluded from this fold by the eligibility rule
    # (not enough warm-up history before the train window).
    excluded: tuple = ()


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    oos_equity: pd.Series
    oos_benchmark_equity: pd.Series
    oos_summary: dict
    oos_benchmark_summary: dict
    initial_balance: float
    # Multiple-testing transparency (brief A7): how many parameter
    # configurations were tried per fold, and in total across folds.
    configurations_tried: int = 0
    configuration_evaluations: int = 0

    @property
    def param_changes(self) -> int:
        """How often the chosen parameters differ from the previous fold."""
        pairs = [(f.fast, f.slow) for f in self.folds]
        return sum(1 for a, b in zip(pairs, pairs[1:]) if a != b)

    @property
    def distinct_params(self) -> list[tuple[int, int]]:
        seen: list[tuple[int, int]] = []
        for f in self.folds:
            if (f.fast, f.slow) not in seen:
                seen.append((f.fast, f.slow))
        return seen


def _evaluate_window(df: pd.DataFrame, start_idx: int, end_idx: int,
                     fast: int, slow: int, initial_balance: float,
                     fee_bps: float, slippage_bps: float,
                     benchmark: bool = False):
    """Backtest bars [start_idx, end_idx) with indicator warm-up.

    Up to 3*slow bars before the window are prepended so the EMAs are
    converged (seed weight ~e**-6 instead of ~13.5% after only `slow`
    bars). Prior bars feed the indicator only: the signal is forced
    flat during warm-up except on the last warm-up bar, whose signal
    may open a position at the first window bar's open, and
    equity/trades are restricted to the window itself. With
    ``benchmark=True`` also returns buy-and-hold with identical
    treatment (buys at the first window bar's open).
    """
    # +1: the last warm-up bar itself must already have 3*slow bars of
    # history behind it, because its signal opens the first position.
    warmup = min(ema_warmup_bars(slow) + 1, start_idx)
    window = df.iloc[start_idx - warmup:end_idx].reset_index(drop=True)

    signal = ema_crossover_signal(window, fast, slow)
    if warmup > 1:
        signal.iloc[:warmup - 1] = 0  # flat during warm-up, no trades counted
    strategy = run_backtest(window, signal, initial_balance,
                            fee_bps, slippage_bps)

    def restrict(result: BacktestResult) -> BacktestResult:
        equity = result.equity.iloc[warmup:]
        start_ts = df["timestamp"].iloc[start_idx]
        trades = [t for t in result.trades if t.entry_time >= start_ts]
        return BacktestResult(equity=equity, trades=trades,
                              initial_balance=initial_balance)

    if not benchmark:
        return restrict(strategy)
    bh_signal = pd.Series(0, index=window.index)
    # Buy at first window bar's open, then hold. With no warm-up bar
    # available the earliest fill run_backtest can make is bar 1's open.
    bh_signal.iloc[max(warmup - 1, 0):] = 1
    bench = run_backtest(window, bh_signal, initial_balance,
                         fee_bps, slippage_bps)
    return restrict(strategy), restrict(bench)


def _chain(fold_equities: list[pd.Series], initial_balance: float) -> pd.Series:
    """Chain per-fold equity curves into one continuous curve.

    Each fold starts flat at `initial_balance` (positions are closed at
    fold end, paying costs), so chaining multiplies the fold growth
    factors. Timestamps stay attached to their own fold's bars.
    """
    pieces = []
    level = initial_balance
    for equity in fold_equities:
        growth = equity / initial_balance
        pieces.append(growth * level)
        level = float(pieces[-1].iloc[-1])
    return pd.concat(pieces)


def walk_forward(df: pd.DataFrame,
                 train_bars: int = 730,
                 test_bars: int = 182,
                 fast_grid: tuple[int, ...] = DEFAULT_FAST_GRID,
                 slow_grid: tuple[int, ...] = DEFAULT_SLOW_GRID,
                 initial_balance: float = 10_000.0,
                 fee_bps: float = 10.0,
                 slippage_bps: float = 5.0,
                 periods_per_year: int = 365,
                 history_bars: int = 0) -> WalkForwardResult:
    """Rolling walk-forward analysis. Defaults suit daily bars:
    2 years train, ~6 months test, stepping one test window at a time.

    The first ``history_bars`` bars are indicator warm-up only: the
    first train window starts at bar ``history_bars`` and pre-window
    bars never count in any metric, trade or Sharpe. This lets the
    caller prepend e.g. pre-2020 daily history so slow EMA candidates
    are eligible (full warm-up) from the first fold, while fold
    structure and OOS windows stay exactly as without history.
    """
    df = df.reset_index(drop=True)
    grid = [(f, s) for f in fast_grid for s in slow_grid if f < s]
    if not grid:
        raise ValueError("empty parameter grid (need fast < slow pairs)")
    if history_bars < 0 or history_bars >= len(df):
        raise ValueError(
            f"history_bars must be in [0, {len(df)}), got {history_bars}")
    if len(df) - history_bars < train_bars + 1:
        raise ValueError(
            f"need at least {train_bars + 1} bars after the "
            f"{history_bars} history bars for one fold, "
            f"got {len(df) - history_bars}")

    folds: list[Fold] = []
    test_start_idx = history_bars + train_bars
    while test_start_idx < len(df):
        test_end_idx = min(test_start_idx + test_bars, len(df))
        train_start_idx = test_start_idx - train_bars
        train = df.iloc[train_start_idx:test_start_idx]

        # Parameter selection uses the train window ONLY for metrics;
        # bars before it feed the EMA warm-up (3*slow) and nothing else,
        # so early train signals are not seed-biased.
        # Eligibility (brief C1): a candidate needs full warm-up
        # history before the train window (ema_warmup_bars(slow) + 1
        # bars, so its signal is already live on the bar before the
        # window and it is active over the entire train window).
        # Otherwise it would sit flat through warm-up, get Sharpe 0 by
        # definition, and could beat every active candidate in a
        # downtrend while being compared over a shorter active window.
        eligible = [(f, s) for f, s in grid
                    if train_start_idx >= ema_warmup_bars(s) + 1]
        excluded = tuple(pair for pair in grid if pair not in eligible)
        if not eligible:
            raise ValueError(
                f"no eligible EMA candidates for fold starting at bar "
                f"{train_start_idx}: every grid candidate needs more "
                f"warm-up history than the {train_start_idx} bars "
                f"available; prepend history (history_bars) or shrink "
                f"the slow grid")
        best: tuple[float, int, int] | None = None
        for fast, slow in eligible:
            result = _evaluate_window(
                df, train_start_idx, test_start_idx, fast, slow,
                initial_balance, fee_bps, slippage_bps)
            sharpe = summarise(result, periods_per_year)["sharpe"]
            if best is None or sharpe > best[0]:
                best = (sharpe, fast, slow)
        train_sharpe, fast, slow = best

        strategy, benchmark = _evaluate_window(
            df, test_start_idx, test_end_idx, fast, slow,
            initial_balance, fee_bps, slippage_bps, benchmark=True)
        folds.append(Fold(
            index=len(folds) + 1,
            train_start=train["timestamp"].iloc[0],
            train_end=train["timestamp"].iloc[-1],
            test_start=df["timestamp"].iloc[test_start_idx],
            test_end=df["timestamp"].iloc[test_end_idx - 1],
            fast=fast, slow=slow, train_sharpe=train_sharpe,
            strategy=summarise(strategy, periods_per_year),
            benchmark=summarise(benchmark, periods_per_year),
            equity=strategy.equity,
            benchmark_equity=benchmark.equity,
            trades=strategy.trades,
            excluded=excluded,
        ))
        test_start_idx = test_end_idx

    oos_equity = _chain([f.equity for f in folds], initial_balance)
    oos_benchmark = _chain([f.benchmark_equity for f in folds], initial_balance)
    all_trades = [t for f in folds for t in f.trades]
    oos_summary = summarise(
        BacktestResult(oos_equity, all_trades, initial_balance), periods_per_year)
    oos_benchmark_summary = summarise(
        BacktestResult(oos_benchmark, [], initial_balance), periods_per_year)
    return WalkForwardResult(
        folds=folds, oos_equity=oos_equity,
        oos_benchmark_equity=oos_benchmark,
        oos_summary=oos_summary, oos_benchmark_summary=oos_benchmark_summary,
        initial_balance=initial_balance,
        configurations_tried=len(grid),
        configuration_evaluations=sum(
            len(grid) - len(f.excluded) for f in folds),
    )


def format_walk_forward(result: WalkForwardResult) -> str:
    lines = [
        "Walk-forward folds (parameters chosen on train, judged on test):",
        f"{'#':>2}  {'test period':<23} {'EMA':<8} {'train Sharpe':>12} "
        f"{'strategy':>10} {'buy&hold':>10} {'max DD':>8} {'trades':>6}",
    ]
    for f in result.folds:
        period = f"{f.test_start.date()}..{f.test_end.date()}"
        lines.append(
            f"{f.index:>2}  {period:<23} {f.fast}/{f.slow:<6} "
            f"{f.train_sharpe:>12.2f} "
            f"{f.strategy['total_return_pct']:>+9.1f}% "
            f"{f.benchmark['total_return_pct']:>+9.1f}% "
            f"-{f.strategy['max_drawdown_pct']:>6.1f}% "
            f"{f.strategy['num_trades']:>6}")
        if f.excluded:
            pairs = ", ".join(f"{a}/{b}" for a, b in f.excluded)
            lines.append(
                f"     excluded (insufficient warm-up history): {pairs}")
    s, b = result.oos_summary, result.oos_benchmark_summary
    lines += [
        "",
        f"Out-of-sample total ({result.folds[0].test_start.date()} .. "
        f"{result.folds[-1].test_end.date()}, {len(result.folds)} folds):",
        f"  strategy   : {result.initial_balance:,.0f} -> "
        f"{s['final_equity']:,.0f} ({s['total_return_pct']:+.1f}%), "
        f"Sharpe {s['sharpe']:.2f}, max drawdown -{s['max_drawdown_pct']:.1f}%, "
        f"{s['num_trades']} trades, win rate {s['win_rate_pct']:.0f}%",
        f"  buy & hold : {result.initial_balance:,.0f} -> "
        f"{b['final_equity']:,.0f} ({b['total_return_pct']:+.1f}%), "
        f"Sharpe {b['sharpe']:.2f}, max drawdown -{b['max_drawdown_pct']:.1f}%",
        f"  parameters : {len(result.distinct_params)} distinct pairs "
        f"{result.distinct_params}, changed {result.param_changes}x "
        f"between {len(result.folds)} folds "
        f"(frequent switching = overfitting signal)",
        f"  configs    : {result.configurations_tried} parameter "
        f"configurations in the grid "
        f"({result.configuration_evaluations} eligible train "
        f"evaluations over {len(result.folds)} folds) -- the winner "
        f"of that many tries is flattered by selection, judge it "
        f"out-of-sample only",
        "  fold ends  : open positions are closed at each fold's last "
        "close (fee + slippage paid, same for buy & hold); the next "
        "fold starts flat and pays entry costs again -- no position "
        "is carried across folds",
    ]
    return "\n".join(lines)


def holdout_slice_summary(result: WalkForwardResult, holdout_start,
                          periods_per_year: int) -> dict:
    """Metrics for the holdout portion of the OOS curves only.

    The chained OOS curve spans dev folds too; logging its summary as a
    holdout result would mix already-seen years with the fresh holdout.
    Slice both curves from the last bar before ``holdout_start`` (so the
    first holdout return is included), rebase to the initial balance, and
    summarise that span alone.
    """
    start = pd.Timestamp(holdout_start, tz="UTC")

    def sliced(equity: pd.Series) -> pd.Series:
        before = equity[equity.index < start]
        part = equity[equity.index >= start]
        if part.empty:
            raise ValueError("no out-of-sample bars in the holdout period")
        if not before.empty:
            part = pd.concat([before.iloc[[-1]], part])
        return part / part.iloc[0] * result.initial_balance

    return {
        "strategy": summarise(
            BacktestResult(sliced(result.oos_equity), [],
                           result.initial_balance), periods_per_year),
        "buy_and_hold": summarise(
            BacktestResult(sliced(result.oos_benchmark_equity), [],
                           result.initial_balance), periods_per_year),
    }


def oos_returns(result: WalkForwardResult) -> pd.Series:
    """Per-bar simple returns of the chained out-of-sample equity curve.

    Only test-window bars contribute: the chained curve contains nothing
    else, so no train/dev return can leak into an OOS Monte Carlo. The
    first test bar's return (versus the starting balance, including any
    entry costs paid at its open) is included, not dropped.
    """
    returns = result.oos_equity.pct_change()
    if len(returns):
        returns.iloc[0] = (result.oos_equity.iloc[0]
                           / result.initial_balance - 1.0)
    return returns.dropna()


def monte_carlo_oos(result: WalkForwardResult, n_sims: int = 2_000,
                    block_size: int = 20, seed: int = 42,
                    ruin_threshold: float = 0.5) -> MonteCarloResult:
    """Circular block bootstrap over the chained OOS returns only.

    Unlike the in-sample Monte Carlo in backtest_montecarlo.py (which
    resamples a bull market the parameters were effectively chosen on),
    these returns were earned with parameters picked before each test
    window, so the percentiles describe out-of-sample behaviour.
    """
    return block_bootstrap(
        oos_returns(result), result.initial_balance, n_sims=n_sims,
        block_size=block_size, seed=seed, ruin_threshold=ruin_threshold)


def holdout_slice_returns(result: WalkForwardResult,
                          holdout_start) -> pd.Series:
    """Per-bar OOS returns on holdout bars only (brief C4).

    Same slicing as holdout_slice_summary: the return earned on the
    first holdout bar (versus the last dev close) belongs to the
    holdout; every dev-bar return is excluded, so a Monte Carlo over
    this series cannot mix already-seen dev years into a holdout
    number.
    """
    start = pd.Timestamp(holdout_start, tz="UTC")
    returns = oos_returns(result)
    sliced = returns[returns.index >= start]
    if sliced.empty:
        raise ValueError("no out-of-sample bars in the holdout period")
    return sliced


def monte_carlo_holdout(result: WalkForwardResult, holdout_start,
                        n_sims: int = 2_000, block_size: int = 20,
                        seed: int = 42,
                        ruin_threshold: float = 0.5) -> MonteCarloResult:
    """Circular block bootstrap over holdout-slice returns only."""
    return block_bootstrap(
        holdout_slice_returns(result, holdout_start),
        result.initial_balance, n_sims=n_sims, block_size=block_size,
        seed=seed, ruin_threshold=ruin_threshold)


def _monte_carlo_dict(mc: MonteCarloResult) -> dict:
    return {
        "n_sims": mc.n_sims,
        "final_equity_percentiles": mc.final_equity_percentiles,
        "max_drawdown_percentiles": mc.max_drawdown_percentiles,
        "prob_loss": mc.prob_loss,
        "prob_ruin": mc.prob_ruin,
    }


def holdout_log_metrics(result: WalkForwardResult, holdout_start,
                        periods_per_year: int,
                        mc_full: MonteCarloResult | None = None,
                        mc_sims: int = 2_000, mc_block_size: int = 20,
                        mc_seed: int = 42) -> dict:
    """Metrics dict for runs/holdout_log.jsonl (brief C4).

    Holdout-only numbers live under "holdout" /
    "monte_carlo_holdout_only"; anything spanning the dev folds as
    well is labelled dev+holdout in its key, so the log can never
    present a dev-contaminated Monte Carlo as a holdout result. The
    holdout-only MC is computed here from the holdout slice; the
    full-curve MC (already run for display) is stored only under its
    dev+holdout key. If the holdout slice is still too short for the
    bootstrap, that is recorded as skipped instead of failing after
    the holdout has already been looked at.
    """
    metrics = {
        "holdout": holdout_slice_summary(result, holdout_start,
                                         periods_per_year),
        "oos_full_dev_plus_holdout": result.oos_summary,
    }
    if mc_full is not None:
        metrics["monte_carlo_oos_full_dev_plus_holdout"] = \
            _monte_carlo_dict(mc_full)
        try:
            metrics["monte_carlo_holdout_only"] = _monte_carlo_dict(
                monte_carlo_holdout(result, holdout_start,
                                    n_sims=mc_sims,
                                    block_size=mc_block_size,
                                    seed=mc_seed))
        except ValueError as exc:
            metrics["monte_carlo_holdout_only"] = {
                "skipped": str(exc),
                "n_holdout_returns": int(len(holdout_slice_returns(
                    result, holdout_start))),
            }
    return metrics
