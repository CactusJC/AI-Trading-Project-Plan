"""Tests for the backtesting package. No network access required."""
import numpy as np
import pandas as pd
import pytest

from trading_ai_project.backtesting import (
    block_bootstrap,
    buy_and_hold,
    download_klines,
    ema_crossover_signal,
    max_drawdown,
    parse_klines_csv,
    run_backtest,
    summarise,
    validate_ohlcv,
)


def make_df(closes, opens=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes.copy() if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(closes), freq="1D", tz="UTC"),
        "open": opens, "high": np.maximum(opens, closes),
        "low": np.minimum(opens, closes), "close": closes,
        "volume": np.ones(len(closes)),
    })


def test_parse_klines_without_header():
    raw = b"1704067200000,100,110,90,105,12.5,1704153599999,0,0,0,0,0\n"
    df = parse_klines_csv(raw)
    assert df.loc[0, "close"] == 105
    assert df.loc[0, "timestamp"] == pd.Timestamp("2024-01-01", tz="UTC")


def test_parse_klines_microsecond_timestamps():
    raw = (b"open_time,open,high,low,close,volume,close_time,quote_volume,"
           b"trades,taker_buy_base,taker_buy_quote,ignore\n"
           b"1704067200000000,100,110,90,105,1,0,0,0,0,0,0\n")
    df = parse_klines_csv(raw)
    assert df.loc[0, "timestamp"] == pd.Timestamp("2024-01-01", tz="UTC")


def test_validate_rejects_bad_ohlc_and_dedupes():
    df = make_df([100, 101, 102])
    dup = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    clean, quality = validate_ohlcv(dup)
    assert len(clean) == 3 and quality.duplicates_removed == 1
    bad = make_df([100, 101])
    bad.loc[0, "high"] = 50
    with pytest.raises(ValueError):
        validate_ohlcv(bad)


def test_no_lookahead_execution_at_next_open():
    # Signal turns long after bar 1 close; entry must use bar 2 open (200),
    # not bar 1 close (100). Price then stays at 200, so equity ~ initial
    # minus costs. With lookahead it would have doubled.
    df = make_df(closes=[100, 100, 200, 200], opens=[100, 100, 200, 200])
    signal = pd.Series([0, 1, 1, 1])
    result = run_backtest(df, signal, 10_000, fee_bps=0, slippage_bps=0)
    assert result.trades[0].entry_price == 200
    assert result.final_equity == pytest.approx(10_000)


def test_fees_and_slippage_reduce_equity():
    df = make_df([100] * 10)
    signal = pd.Series([1] * 10)
    free = run_backtest(df, signal, 10_000, fee_bps=0, slippage_bps=0)
    costly = run_backtest(df, signal, 10_000, fee_bps=100, slippage_bps=100)
    assert free.final_equity == pytest.approx(10_000)
    assert costly.final_equity < 9_700  # ~2% round trip in costs


def test_buy_and_hold_matches_price_move():
    df = make_df([100, 110, 121])
    result = buy_and_hold(df, 10_000, fee_bps=0, slippage_bps=0)
    # Enters at bar 1 open (=110), exits at final close 121 -> +10%.
    assert result.final_equity == pytest.approx(11_000)


def test_ema_signal_warmup_is_flat():
    # Warm-up is 3*slow bars: after only `slow` bars the EMA seed price
    # still carries ~13.5% weight, so early signals would be biased.
    df = make_df(np.linspace(100, 200, 300))
    signal = ema_crossover_signal(df, fast=5, slow=20)
    assert signal.iloc[:60].sum() == 0  # 3*slow=60
    assert signal.iloc[-1] == 1
    with pytest.raises(ValueError):
        ema_crossover_signal(df, fast=20, slow=5)


def test_metrics_and_drawdown():
    df = make_df([100, 120, 60, 90])
    result = buy_and_hold(df, 10_000, fee_bps=0, slippage_bps=0)
    assert max_drawdown(result.equity) == pytest.approx(0.5)
    m = summarise(result, periods_per_year=365)
    assert m["num_trades"] == 1
    assert m["max_drawdown_pct"] == pytest.approx(50.0)


def test_monte_carlo_deterministic_and_sane():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.001, 0.02, 500))
    a = block_bootstrap(returns, 10_000, n_sims=500, seed=7)
    b = block_bootstrap(returns, 10_000, n_sims=500, seed=7)
    assert a.final_equity_percentiles == b.final_equity_percentiles
    p = a.final_equity_percentiles
    assert p[5] < p[50] < p[95]
    assert 0 <= a.prob_loss <= 1 and 0 <= a.prob_ruin <= 1


def test_monte_carlo_all_negative_returns_lose():
    returns = pd.Series([-0.01] * 200)
    mc = block_bootstrap(returns, 10_000, n_sims=100, seed=1)
    assert mc.prob_loss == 1.0
    assert mc.final_equity_percentiles[50] < 10_000


def test_validate_rejects_non_finite_prices():
    for bad_value in (np.nan, np.inf, -np.inf):
        df = make_df([100, 101, 102])
        df.loc[1, "close"] = bad_value
        with pytest.raises(ValueError):
            validate_ohlcv(df)


def test_download_klines_excludes_bar_after_end_date(tmp_path):
    import zipfile
    from datetime import date

    # Daily bars 2024-01-30 .. 2024-02-02 in the January archive file;
    # asking for end=2024-01-31 must not include the 2024-02-01 bar.
    rows = []
    for day in (30, 31):
        ts = int(pd.Timestamp(f"2024-01-{day}", tz="UTC").timestamp() * 1000)
        rows.append(f"{ts},100,110,90,105,1,{ts},0,0,0,0,0")
    for day in (1, 2):
        ts = int(pd.Timestamp(f"2024-02-0{day}", tz="UTC").timestamp() * 1000)
        rows.append(f"{ts},100,110,90,105,1,{ts},0,0,0,0,0")
    with zipfile.ZipFile(tmp_path / "BTCUSDT-1d-2024-01.zip", "w") as zf:
        zf.writestr("BTCUSDT-1d-2024-01.csv", "\n".join(rows) + "\n")

    df, quality = download_klines(
        "BTCUSDT", "1d", date(2024, 1, 30), date(2024, 1, 31),
        cache_dir=tmp_path,
    )
    assert quality.rows == 2
    assert quality.end == pd.Timestamp("2024-01-31", tz="UTC")
