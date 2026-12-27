"""G1: grid-bot backtest (brief G, AGENTS.md).

Exchange grid bots advertise "grid APR" (profit from completed
buy+sell pairs only), which excludes the profit/loss on the BTC the
bot holds. This backtest reports total PnL and decomposes it into
grid profit (completed cycles) and inventory PnL (everything else:
mark-to-market of held BTC, open lots, initial purchase fee), so
grid APR can be read next to total APR.

Setup (pre-declared in AGENTS.md): 1m Binance BTCUSDT as a proxy for
OKX BTC/USDC, dev train+validation only (through 2025-02-06; the
2025 test slice and 2026 holdout are never loaded), geometric grid,
100 levels, range = start price x [0.7, 1.4], starting 50% BTC /
50% cash. Variant (b): after 7 consecutive days with the close
outside the range, realise the inventory and restart a new range
around the current price. Sensitivity row: maker fee 0.10%.

Fills: a limit order fills only if the 1m bar trades THROUGH the
level (low < buy level, high > sell level), at the level price,
maker fee per side, no slippage. Orders created by a fill in a bar
are not eligible until the next bar (no same-bar round trips, since
the order inside a bar is unknown). Pre-existing orders on both
sides can fill in one wide bar; they are different lots.

Order model: buy orders below the start price share the cash half
equally (equal quote per level); sell orders above share the BTC
half equally (equal quantity per level). A filled buy places its
paired sell one level up with the bought quantity; a filled sell
places its paired buy one level down funded by the sale proceeds.
A completed cycle is a sell of a lot that was bought inside the
window; grid profit is its proceeds net of fees minus its buy cost
including fees. The initial inventory lots have no buy cost inside
the window, so their result lands in inventory PnL, exactly the
part grid APR hides.

Windows: 114-day runs started on the first day of every month,
fully inside the train+validation data; the whole distribution is
reported. Benchmarks per window with the same maker fee:
buy-and-hold, cash, and a 50/50 portfolio rebalanced daily (the
fair bar: a grid is a fine-grained rebalancer). Sharpe and max
drawdown use daily equity (start value plus each day close) for
grid and benchmarks alike. Final equity is marked at the last
close without a liquidation fee, for grid and benchmarks alike.

Gate "grid edge" (pre-declared): the median window beats the 50/50
rebalanced portfolio on BOTH total return and Sharpe, and the grid
beats it on total return in >= 60% of windows. The worst grid
window is reported next to buy-and-hold's worst window.
"""
from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import pandas as pd

from trading_ai_project.rl.common import load_data

CAPITAL = 10_000.0
N_LEVELS = 100
RANGE_LO = 0.7
RANGE_HI = 1.4
MAKER_FEE = 0.0008
SENSITIVITY_FEE = 0.0010
WINDOW_DAYS = 114
RESTART_DAYS = 7
BARS_PER_DAY = 24 * 60
# Train+validation ends here (first 85% of dev data, as in E1/F1).
DEV_TRAIN_VAL_END = "2025-02-06"


def grid_levels(start_price: float, n_levels: int = N_LEVELS,
                lo: float = RANGE_LO, hi: float = RANGE_HI) -> list[float]:
    """Geometric levels from start*lo to start*hi, inclusive."""
    ratio = (hi / lo) ** (1.0 / (n_levels - 1))
    return [start_price * lo * ratio ** i for i in range(n_levels)]


class GridBot:
    """One grid segment; restart() re-ranges around a new price."""

    def __init__(self, capital: float, start_price: float,
                 fee: float = MAKER_FEE, n_levels: int = N_LEVELS):
        self.fee = fee
        self.n_levels = n_levels
        self.grid_profit = 0.0
        self.cycles = 0
        self.fills = 0
        self.restarts = 0
        self.outside_bars = 0
        self._setup(capital, start_price)

    def _setup(self, capital: float, start_price: float) -> None:
        self.levels = grid_levels(start_price, self.n_levels)
        self.start_price = start_price
        # buy_orders[i]: list of reserved quote amounts at level i.
        # sell_orders[j]: list of [quantity, buy_cost_or_None] at level j.
        self.buy_orders: list[list[float]] = [[] for _ in range(self.n_levels)]
        self.sell_orders: list[list[list]] = [[] for _ in range(self.n_levels)]
        buy_idx = [i for i, lv in enumerate(self.levels) if lv < start_price]
        sell_idx = [j for j, lv in enumerate(self.levels) if lv > start_price]
        quote_each = 0.5 * capital / len(buy_idx)
        for i in buy_idx:
            self.buy_orders[i].append(quote_each)
        qty_total = 0.5 * capital / (start_price * (1.0 + self.fee))
        qty_each = qty_total / len(sell_idx)
        for j in sell_idx:
            self.sell_orders[j].append([qty_each, None])
        self.cash = 0.5 * capital  # includes quote reserved in buy orders
        self.btc = qty_total
        self.highest_buy = max(buy_idx)
        self.lowest_sell = min(sell_idx)
        self.consecutive_outside = 0

    def equity(self, price: float) -> float:
        return self.cash + self.btc * price

    def restart(self, price: float) -> None:
        """Realise inventory at price (maker fee) and re-range."""
        capital = self.cash + self.btc * price * (1.0 - self.fee)
        self.restarts += 1
        self._setup(capital, price)

    def step_bar(self, high: float, low: float, close: float,
                 restart_after_bars: int | None = None) -> None:
        """Process one 1m bar. New orders wait until the next bar."""
        levels = self.levels
        fee = self.fee
        # Buys fill where low trades through the level: level > low.
        first_buy = bisect_right(levels, low)
        # Sells fill where high trades through the level: level < high.
        last_sell = bisect_left(levels, high) - 1
        new_buys: list[tuple[int, float]] = []
        new_sells: list[tuple[int, float, float]] = []
        if self.highest_buy >= first_buy:
            for i in range(first_buy, self.highest_buy + 1):
                orders = self.buy_orders[i]
                if not orders:
                    continue
                self.buy_orders[i] = []
                price = levels[i]
                for quote in orders:
                    qty = quote * (1.0 - fee) / price
                    self.cash -= quote
                    self.btc += qty
                    self.fills += 1
                    new_sells.append((i + 1, qty, quote))
            while self.highest_buy >= 0 and not self.buy_orders[self.highest_buy]:
                self.highest_buy -= 1
        if self.lowest_sell <= last_sell:
            for j in range(self.lowest_sell, last_sell + 1):
                orders = self.sell_orders[j]
                if not orders:
                    continue
                self.sell_orders[j] = []
                price = levels[j]
                for qty, cost in orders:
                    proceeds = qty * price * (1.0 - fee)
                    self.btc -= qty
                    self.cash += proceeds
                    self.fills += 1
                    if cost is not None:
                        self.grid_profit += proceeds - cost
                        self.cycles += 1
                    new_buys.append((j - 1, proceeds))
            while (self.lowest_sell < self.n_levels
                   and not self.sell_orders[self.lowest_sell]):
                self.lowest_sell += 1
        for idx, quote in new_buys:
            self.buy_orders[idx].append(quote)
            if idx > self.highest_buy:
                self.highest_buy = idx
        for idx, qty, cost in new_sells:
            self.sell_orders[idx].append([qty, cost])
            if idx < self.lowest_sell:
                self.lowest_sell = idx
        if close < levels[0] or close > levels[-1]:
            self.outside_bars += 1
            self.consecutive_outside += 1
            if (restart_after_bars is not None
                    and self.consecutive_outside >= restart_after_bars):
                self.restart(close)
        else:
            self.consecutive_outside = 0


def _sharpe_maxdd(daily_equity: np.ndarray) -> tuple[float, float]:
    """Annualised Sharpe and max drawdown from daily equity points."""
    equity = np.asarray(daily_equity, dtype=float)
    if len(equity) < 3:
        return 0.0, 0.0
    returns = np.diff(equity) / equity[:-1]
    std = returns.std(ddof=1)
    sharpe = float(returns.mean() / std * math.sqrt(365)) if std > 0 else 0.0
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min(equity / peak - 1.0))
    return sharpe, max_dd


def run_grid_window(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    start_price: float, fee: float = MAKER_FEE,
                    restart: bool = False,
                    capital: float = CAPITAL,
                    daily_end_indices: list[int] | None = None,
                    days: float | None = None) -> dict:
    """Run one window of 1m bars; daily equity sampling.

    daily_end_indices: bar indices (relative to the window) after
    which to sample daily equity, chosen by timestamp so missing
    bars cannot stretch the window. Defaults to every 1440 bars.
    """
    bot = GridBot(capital, start_price, fee=fee)
    restart_after = RESTART_DAYS * BARS_PER_DAY if restart else None
    daily = [bot.equity(start_price)]
    sample_at = (set(daily_end_indices) if daily_end_indices is not None
                 else None)
    highs, lows, closes = high.tolist(), low.tolist(), close.tolist()
    for t in range(len(closes)):
        bot.step_bar(highs[t], lows[t], closes[t],
                     restart_after_bars=restart_after)
        if sample_at is not None:
            if t in sample_at:
                daily.append(bot.equity(closes[t]))
        elif (t + 1) % BARS_PER_DAY == 0:
            daily.append(bot.equity(closes[t]))
    final = bot.equity(closes[-1])
    if sample_at is None and (len(daily) == 1
                              or len(closes) % BARS_PER_DAY != 0):
        daily.append(final)
    sharpe, max_dd = _sharpe_maxdd(np.array(daily))
    days = days if days is not None else len(closes) / BARS_PER_DAY
    total_pnl = final - capital
    return {
        "final_equity": final,
        "total_return_pct": total_pnl / capital * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd * 100,
        "grid_profit": bot.grid_profit,
        "grid_profit_pct": bot.grid_profit / capital * 100,
        "inventory_pnl": total_pnl - bot.grid_profit,
        "inventory_pnl_pct": (total_pnl - bot.grid_profit) / capital * 100,
        "grid_apr_pct": bot.grid_profit / capital * 365 / days * 100,
        "total_apr_pct": total_pnl / capital * 365 / days * 100,
        "cycles": bot.cycles,
        "fills": bot.fills,
        "restarts": bot.restarts,
        "outside_range_pct": bot.outside_bars / len(closes) * 100,
        "btc_fraction_end": (bot.btc * closes[-1] / final if final else 0.0),
        "cash_end": bot.cash,
        "btc_end": bot.btc,
    }


def benchmark_window(daily_close: np.ndarray, start_price: float,
                     fee: float = MAKER_FEE,
                     capital: float = CAPITAL) -> dict:
    """Buy-and-hold, cash and daily-rebalanced 50/50, same fee.

    daily_close: close at each day end (114 values for a full window).
    """
    closes = np.asarray(daily_close, dtype=float)
    # Buy-and-hold: all in at start, fee on entry, marked at the end.
    bh_qty = capital / (start_price * (1.0 + fee))
    bh_daily = np.concatenate(([capital / (1.0 + fee)], bh_qty * closes))
    bh_sharpe, bh_dd = _sharpe_maxdd(bh_daily)
    # 50/50 rebalanced daily: half bought at start (fee), then each
    # day the drifted weight is traded back to 50% paying the fee on
    # the traded fraction.
    equity = 0.5 * capital + 0.5 * capital / (1.0 + fee)
    pf_daily = [equity]
    prev = start_price
    for price in closes:
        r = price / prev - 1.0
        equity *= 1.0 + 0.5 * r
        weight_after = 0.5 * (1.0 + r) / (1.0 + 0.5 * r)
        equity *= 1.0 - abs(weight_after - 0.5) * fee
        pf_daily.append(equity)
        prev = price
    pf_sharpe, pf_dd = _sharpe_maxdd(np.array(pf_daily))
    return {
        "buy_hold_return_pct": (bh_daily[-1] / capital - 1.0) * 100,
        "buy_hold_sharpe": bh_sharpe,
        "buy_hold_max_drawdown_pct": bh_dd * 100,
        "cash_return_pct": 0.0,
        "rebalanced_return_pct": (pf_daily[-1] / capital - 1.0) * 100,
        "rebalanced_sharpe": pf_sharpe,
        "rebalanced_max_drawdown_pct": pf_dd * 100,
    }


def window_starts(timestamps: pd.Series,
                  window_days: int = WINDOW_DAYS) -> list[int]:
    """Bar indices of month-first starts whose window fits the data."""
    ts = pd.DatetimeIndex(timestamps)
    starts = []
    month_starts = pd.date_range(ts[0].normalize().replace(day=1),
                                 ts[-1], freq="MS", tz="UTC")
    window = pd.Timedelta(days=window_days)
    data_end = ts[-1] + pd.Timedelta(minutes=1)
    for start in month_starts:
        if start < ts[0] or start + window > data_end:
            continue
        idx = int(ts.searchsorted(start))
        if idx < len(ts) and ts[idx] == start:
            starts.append(idx)
    return starts


def window_bounds(timestamps: pd.Series, start_idx: int,
                  window_days: int = WINDOW_DAYS) -> tuple[int, list[int]]:
    """Exclusive end index and daily-end indices by timestamp.

    Bounding by row count would let missing bars stretch a window
    past its declared calendar horizon; bounding by timestamp keeps
    every run inside [start, start + window_days).
    """
    ts = pd.DatetimeIndex(timestamps)
    start = ts[start_idx]
    end_idx = int(ts.searchsorted(start + pd.Timedelta(days=window_days)))
    daily_ends = []
    for d in range(1, window_days + 1):
        idx = int(ts.searchsorted(start + pd.Timedelta(days=d))) - 1
        daily_ends.append(idx - start_idx)
    return end_idx, daily_ends


def run_study(df: pd.DataFrame) -> dict:
    """All windows x {base, restart, fee sensitivity} + benchmarks."""
    starts = window_starts(df["timestamp"])
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    windows = []
    for s in starts:
        end_idx, daily_ends = window_bounds(df["timestamp"], s)
        sl = slice(s, end_idx)
        start_price = float(open_[s])
        daily_close = close[s + np.array(daily_ends)]
        grid_kw = {"daily_end_indices": daily_ends,
                   "days": float(WINDOW_DAYS)}
        row = {
            "start": str(df["timestamp"].iloc[s].date()),
            "end": str(df["timestamp"].iloc[end_idx - 1].date()),
            "start_price": start_price,
            "end_price": float(close[end_idx - 1]),
            "base": run_grid_window(high[sl], low[sl], close[sl],
                                    start_price, **grid_kw),
            "restart": run_grid_window(high[sl], low[sl], close[sl],
                                       start_price, restart=True, **grid_kw),
            "fee_sensitivity": run_grid_window(
                high[sl], low[sl], close[sl], start_price,
                fee=SENSITIVITY_FEE, **grid_kw),
            "benchmarks": benchmark_window(daily_close, start_price),
            # Sensitivity row is compared at its own fee, not 0.08%.
            "benchmarks_sensitivity": benchmark_window(
                daily_close, start_price, fee=SENSITIVITY_FEE),
        }
        windows.append(row)
        print(f"{row['start']} base {row['base']['total_return_pct']:+.2f}% "
              f"restart {row['restart']['total_return_pct']:+.2f}% "
              f"50/50 {row['benchmarks']['rebalanced_return_pct']:+.2f}% "
              f"B&H {row['benchmarks']['buy_hold_return_pct']:+.2f}%")
    return {"windows": windows, "summary": summarise(windows)}


def _median_quartiles(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(arr)),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def summarise(windows: list[dict]) -> dict:
    """Distribution summary and the pre-declared gate (base variant)."""
    summary: dict = {"n_windows": len(windows)}
    for variant in ("base", "restart", "fee_sensitivity"):
        summary[variant] = {
            key: _median_quartiles([w[variant][key] for w in windows])
            for key in ("total_return_pct", "sharpe", "max_drawdown_pct",
                        "grid_profit_pct", "inventory_pnl_pct",
                        "grid_apr_pct", "total_apr_pct", "cycles",
                        "outside_range_pct")
        }
        bench_key = ("benchmarks_sensitivity"
                     if variant == "fee_sensitivity" else "benchmarks")
        summary[variant]["win_vs_rebalanced_pct"] = float(np.mean([
            w[variant]["total_return_pct"]
            > w[bench_key]["rebalanced_return_pct"] for w in windows
        ]) * 100)
        summary[variant]["sharpe_win_vs_rebalanced_pct"] = float(np.mean([
            w[variant]["sharpe"] > w[bench_key]["rebalanced_sharpe"]
            for w in windows]) * 100)
    summary["benchmarks"] = {
        key: _median_quartiles([w["benchmarks"][key] for w in windows])
        for key in ("buy_hold_return_pct", "buy_hold_sharpe",
                    "buy_hold_max_drawdown_pct", "rebalanced_return_pct",
                    "rebalanced_sharpe", "rebalanced_max_drawdown_pct")
    }
    base = summary["base"]
    bench = summary["benchmarks"]
    summary["gate"] = {
        "median_return_beats_rebalanced": bool(
            base["total_return_pct"]["median"]
            > bench["rebalanced_return_pct"]["median"]),
        "median_sharpe_beats_rebalanced": bool(
            base["sharpe"]["median"] > bench["rebalanced_sharpe"]["median"]),
        "win_rate_pct": base["win_vs_rebalanced_pct"],
        "win_rate_at_least_60": bool(base["win_vs_rebalanced_pct"] >= 60),
        "worst_grid_return_pct": base["total_return_pct"]["min"],
        "worst_buy_hold_return_pct": bench["buy_hold_return_pct"]["min"],
    }
    summary["gate"]["grid_edge"] = bool(
        summary["gate"]["median_return_beats_rebalanced"]
        and summary["gate"]["median_sharpe_beats_rebalanced"]
        and summary["gate"]["win_rate_at_least_60"])
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=DEV_TRAIN_VAL_END,
                    help="train+validation end; later dates are refused")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    if args.end > DEV_TRAIN_VAL_END:
        raise SystemExit(
            f"--end {args.end} is past train+validation "
            f"({DEV_TRAIN_VAL_END}); test slice/holdout stay untouched")
    df = load_data(args.symbol, "1m", args.start, end=args.end,
                   cache_dir=args.cache_dir)
    print(f"1m train+validation: {len(df)} bars "
          f"({df['timestamp'].iloc[0].date()} .. "
          f"{df['timestamp'].iloc[-1].date()}); test/holdout untouched")
    result = run_study(df)
    s = result["summary"]
    print(f"\n{s['n_windows']} windows of {WINDOW_DAYS} days")
    for variant in ("base", "restart", "fee_sensitivity"):
        v = s[variant]
        print(f"{variant:<16} median return "
              f"{v['total_return_pct']['median']:+.2f}% "
              f"(q1 {v['total_return_pct']['q1']:+.2f}, "
              f"q3 {v['total_return_pct']['q3']:+.2f}) "
              f"Sharpe {v['sharpe']['median']:.2f} "
              f"grid APR {v['grid_apr_pct']['median']:.1f}% "
              f"total APR {v['total_apr_pct']['median']:.1f}% "
              f"win vs 50/50 {v['win_vs_rebalanced_pct']:.0f}%")
    b = s["benchmarks"]
    print(f"{'50/50 daily':<16} median return "
          f"{b['rebalanced_return_pct']['median']:+.2f}% "
          f"Sharpe {b['rebalanced_sharpe']['median']:.2f}")
    print(f"{'buy-and-hold':<16} median return "
          f"{b['buy_hold_return_pct']['median']:+.2f}% "
          f"Sharpe {b['buy_hold_sharpe']['median']:.2f} "
          f"worst {b['buy_hold_return_pct']['min']:+.2f}%")
    print("Gate:", "GRID EDGE" if s["gate"]["grid_edge"] else
          "NO-GO; grid profit does not beat rebalancing after fees")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
