"""Rolling walk-forward / out-of-sample evaluation of the EMA crossover.

The point of walk-forward testing is to measure what the strategy would
have done with parameters chosen *without* seeing the future:

- Split the series into rolling folds: a train window followed by a test
  window, then step forward by one test window and repeat.
- In each train window, pick the EMA parameter pair with the best Sharpe
  ratio from a small grid. Only train data may influence that choice.
- Evaluate the chosen parameters on the following test window only.
  Bars before the test window serve purely as indicator warm-up: the
  signal is forced flat during warm-up, so no warm-up trade is counted,
  but a position may open at the first test bar's open based on the last
  warm-up bar's signal (exactly like live trading would).
- Chain the test windows together into one out-of-sample equity curve
  and compare it with buy-and-hold over the same test windows.

If the in-sample optimum keeps changing from fold to fold, or the
out-of-sample result collapses versus the in-sample backtest, that is
the classic signature of overfitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .engine import BacktestResult, ema_crossover_signal, run_backtest
from .metrics import summarise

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


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    oos_equity: pd.Series
    oos_benchmark_equity: pd.Series
    oos_summary: dict
    oos_benchmark_summary: dict
    initial_balance: float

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


def _evaluate_test_window(df: pd.DataFrame, test_start_idx: int,
                          test_end_idx: int, fast: int, slow: int,
                          initial_balance: float, fee_bps: float,
                          slippage_bps: float) -> tuple[BacktestResult, BacktestResult]:
    """Backtest bars [test_start_idx, test_end_idx) with indicator warm-up.

    Up to `slow` bars before the test window are prepended so the EMAs are
    warmed up. The signal is forced flat during warm-up except on the last
    warm-up bar, whose signal may open a position at the first test bar's
    open. Equity/trades are then restricted to the test window itself.
    Buy-and-hold gets the identical treatment (buys at the first test
    bar's open) so both pay the same entry timing and costs.
    """
    warmup = min(slow, test_start_idx)
    start_idx = test_start_idx - warmup
    window = df.iloc[start_idx:test_end_idx].reset_index(drop=True)

    signal = ema_crossover_signal(window, fast, slow)
    if warmup > 1:
        signal.iloc[:warmup - 1] = 0  # flat during warm-up, no trades counted
    strategy = run_backtest(window, signal, initial_balance, fee_bps, slippage_bps)

    bh_signal = pd.Series(0, index=window.index)
    bh_signal.iloc[warmup - 1:] = 1  # buy at first test bar's open, then hold
    benchmark = run_backtest(window, bh_signal, initial_balance, fee_bps, slippage_bps)

    def restrict(result: BacktestResult) -> BacktestResult:
        equity = result.equity.iloc[warmup:]
        test_start_ts = df["timestamp"].iloc[test_start_idx]
        trades = [t for t in result.trades if t.entry_time >= test_start_ts]
        return BacktestResult(equity=equity, trades=trades,
                              initial_balance=initial_balance)

    return restrict(strategy), restrict(benchmark)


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
                 periods_per_year: int = 365) -> WalkForwardResult:
    """Rolling walk-forward analysis. Defaults suit daily bars:
    2 years train, ~6 months test, stepping one test window at a time."""
    df = df.reset_index(drop=True)
    grid = [(f, s) for f in fast_grid for s in slow_grid if f < s]
    if not grid:
        raise ValueError("empty parameter grid (need fast < slow pairs)")
    if len(df) < train_bars + 1:
        raise ValueError(
            f"need at least {train_bars + 1} bars for one fold, got {len(df)}")

    folds: list[Fold] = []
    test_start_idx = train_bars
    while test_start_idx < len(df):
        test_end_idx = min(test_start_idx + test_bars, len(df))
        train = df.iloc[test_start_idx - train_bars:test_start_idx] \
                  .reset_index(drop=True)

        # Parameter selection uses the train window ONLY.
        best: tuple[float, int, int] | None = None
        for fast, slow in grid:
            signal = ema_crossover_signal(train, fast, slow)
            result = run_backtest(train, signal, initial_balance,
                                  fee_bps, slippage_bps)
            sharpe = summarise(result, periods_per_year)["sharpe"]
            if best is None or sharpe > best[0]:
                best = (sharpe, fast, slow)
        train_sharpe, fast, slow = best

        strategy, benchmark = _evaluate_test_window(
            df, test_start_idx, test_end_idx, fast, slow,
            initial_balance, fee_bps, slippage_bps)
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
