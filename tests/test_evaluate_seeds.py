"""A4/A5/D1: exit-cost fairness + multi-seed evaluation.

Synthetic data and fake policies only; no network, no torch/SB3.
"""
import argparse

import numpy as np
import pandas as pd
import pytest

import evaluate_ppo
import evaluate_seeds


def make_df(n=600):
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n,
                                   freq="15min", tz="UTC"),
        "open": opens,
        "high": np.maximum(opens, closes) * 1.001,
        "low": np.minimum(opens, closes) * 0.999,
        "close": closes,
        "volume": np.full(n, 100.0),
    })


def eval_args():
    return argparse.Namespace(fee_bps=10.0, slippage_bps=5.0,
                              allow_short=False, initial=10_000.0,
                              interval="15m")


class FlatModel:
    def predict(self, obs, deterministic=True):
        return 0, None


class LongModel:
    def predict(self, obs, deterministic=True):
        return 1, None


# -- A5: exit cost -------------------------------------------------------

def test_apply_exit_cost_charges_open_position_only():
    equity = pd.Series([10_000.0, 11_000.0])
    adjusted, cost = evaluate_ppo.apply_exit_cost(equity, 1, 10.0, 5.0)
    assert cost == pytest.approx(11_000.0 * 0.0015)
    assert adjusted.iloc[-1] == pytest.approx(11_000.0 - cost)
    assert adjusted.iloc[0] == 10_000.0  # earlier points untouched
    # Flat at the end: nothing to close, nothing charged.
    adjusted, cost = evaluate_ppo.apply_exit_cost(equity, 0, 10.0, 5.0)
    assert cost == 0.0
    assert adjusted.equals(equity)
    # Short close pays the same rate.
    _adjusted, cost = evaluate_ppo.apply_exit_cost(equity, -1, 10.0, 5.0)
    assert cost == pytest.approx(11_000.0 * 0.0015)


def test_run_policy_charges_exit_cost_like_baselines():
    test_df = make_df(600)
    equity, info = evaluate_ppo.run_policy(LongModel(), test_df,
                                          eval_args())
    assert info["position"] == 1
    assert info["exit_cost"] > 0
    # Final equity is net: gross = net + exit cost, rate 15 bps of gross.
    gross = equity.iloc[-1] + info["exit_cost"]
    assert info["exit_cost"] == pytest.approx(gross * 0.0015)
    assert info["total_costs"] >= info["exit_cost"]
    # Flat policy pays no exit cost.
    _equity, info = evaluate_ppo.run_policy(FlatModel(), test_df,
                                           eval_args())
    assert info["position"] == 0
    assert info["exit_cost"] == 0.0


# -- A4: discovery, summary, verdict ------------------------------------

def test_discover_seed_models(tmp_path):
    for seed in (2, 0, 10):
        best = tmp_path / f"seed_{seed}" / "best"
        best.mkdir(parents=True)
        (best / "best_model.zip").write_bytes(b"dummy")
    # Decoys: no best model, wrong name, plain file.
    (tmp_path / "seed_1").mkdir()
    (tmp_path / "seed_x" / "best").mkdir(parents=True)
    (tmp_path / "seed_x" / "best" / "best_model.zip").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("hi")
    found = evaluate_seeds.discover_seed_models(tmp_path)
    assert [seed for seed, _path in found] == [0, 2, 10]
    assert evaluate_seeds.discover_seed_models(tmp_path / "missing") == []


def row(return_pct, sharpe=0.5, dd=20.0, trades=20, exposure=50.0):
    # Defaults are a genuinely trading policy (D1): >=10 trades and
    # exposure inside 5-95%, so verdict tests are not degenerate.
    return {"total_return_pct": return_pct, "sharpe": sharpe,
            "max_drawdown_pct": dd, "num_trades": trades,
            "exposure_pct": exposure}


EMA = {"total_return_pct": 10.0, "sharpe": 0.4}
BH = {"total_return_pct": 30.0, "sharpe": 0.3}


def test_median_and_iqr():
    rows = [row(0.0), row(10.0), row(20.0), row(30.0), row(100.0)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary["return_pct"]["median"] == pytest.approx(20.0)
    assert summary["return_pct"]["q1"] == pytest.approx(10.0)
    assert summary["return_pct"]["q3"] == pytest.approx(30.0)
    assert summary["return_pct"]["iqr"] == pytest.approx(20.0)
    assert summary["seeds_beating_ema"] == 3
    assert summary["seeds_beating_buy_and_hold"] == 1


def test_verdict_inconclusive_below_five_seeds():
    # Even unanimous wins on return AND Sharpe: too few seeds (C3).
    for n in (1, 3, 4):
        rows = [row(50.0, sharpe=1.0)] * n
        summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
        assert summary["verdict"] == "inconclusive"
        assert summary["verdict_criteria"]["enough_seeds"] is False
    # And unanimous losses are inconclusive too, not "no edge".
    rows = [row(-50.0, sharpe=-1.0)] * 4
    assert evaluate_seeds.summarise_seeds(rows, EMA, BH)["verdict"] \
        == "inconclusive"


def test_verdict_edge_requires_return_and_sharpe():
    # 5 seeds, strict majority + median beat EMA, buy-and-hold AND
    # cash on both return and Sharpe (D1): edge.
    rows = [row(40.0, 0.6), row(50.0, 0.7), row(45.0, 0.5),
            row(5.0, 0.1), row(0.0, 0.0)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary["verdict"] == "edge"
    assert all(summary["verdict_criteria"].values())
    assert summary["seeds_beating_all_baselines_return_and_sharpe"] == 3


def test_verdict_high_return_low_sharpe_is_no_edge():
    # Simply long more often in a bull period: every seed beats EMA
    # on return, none on Sharpe. Must not be "edge" (C3).
    rows = [row(80.0, 0.2), row(70.0, 0.1), row(60.0, 0.3),
            row(90.0, 0.0), row(50.0, 0.2)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary["seeds_beating_ema"] == 5
    assert summary["seeds_beating_ema_sharpe"] == 0
    assert summary["verdict"] == "no edge"
    criteria = summary["verdict_criteria"]
    assert criteria["median_beats_all_baselines_return"] is True
    assert criteria["median_beats_all_baselines_sharpe"] is False
    assert criteria[
        "majority_beats_all_baselines_return_and_sharpe"] is False


def test_verdict_majority_and_median_boundaries():
    # Exactly half beating all baselines on both is not a strict
    # majority.
    rows = [row(40.0, 0.6), row(50.0, 0.7), row(60.0, 0.8),
            row(0.0, 0.0), row(-5.0, -0.1), row(5.0, 0.1)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary[
        "seeds_beating_all_baselines_return_and_sharpe"] == 3
    assert summary["verdict"] == "no edge"
    # Majority beats all baselines on both, but the median Sharpe
    # only ties EMA, the best baseline Sharpe (strictly greater
    # required): no edge.
    rows = [row(50.0, 0.9), row(40.0, 0.8), row(35.0, 0.4),
            row(20.0, 0.4), row(-20.0, -0.5)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary["sharpe"]["median"] == pytest.approx(0.4)
    assert summary["verdict_criteria"][
        "median_beats_all_baselines_sharpe"] is False
    assert summary["verdict"] == "no edge"
    # One lucky seed among five: no edge.
    rows = [row(100.0, 2.0)] + [row(0.0, 0.0)] * 4
    assert evaluate_seeds.summarise_seeds(rows, EMA, BH)["verdict"] \
        == "no edge"
    with pytest.raises(ValueError):
        evaluate_seeds.summarise_seeds([], EMA, BH)


def test_format_report_shows_criteria():
    rows = [dict(seed=i, **row(50.0, sharpe=1.0)) for i in range(3)]
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    report = evaluate_seeds.format_report(rows, summary)
    assert "Verdict: inconclusive" in report
    assert "3 seeds" in report
    assert "[ ] at least 5 seeds" in report
    assert "[x] median Sharpe beats all baselines" in report


def test_evaluate_seed_models_with_fake_policies():
    test_df = make_df(600)
    models = [(0, "seed_0/best/best_model.zip", FlatModel()),
              (1, "seed_1/best/best_model.zip", LongModel())]
    rows, summary, (ema, bh) = evaluate_seeds.evaluate_seed_models(
        models, test_df, None, eval_args())
    assert [r["seed"] for r in rows] == [0, 1]
    assert rows[0]["total_return_pct"] == pytest.approx(0.0)
    assert rows[0]["num_trades"] == 0
    assert rows[1]["num_trades"] == 1
    assert rows[0]["exposure_pct"] == pytest.approx(0.0)
    assert rows[1]["exposure_pct"] > 95.0
    assert summary["n_seeds"] == 2
    assert summary["verdict"] == "inconclusive"  # only 2 seeds
    report = evaluate_seeds.format_report(rows, summary)
    assert "Verdict:" in report and "median return" in report


def test_no_models_is_friendly_error(tmp_path, capsys):
    rc = evaluate_seeds.main(["--runs-dir", str(tmp_path / "runs")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "No seed models found" in err
    assert "train_ppo.py" in err


def test_help_works_without_torch(capsys):
    with pytest.raises(SystemExit) as excinfo:
        evaluate_seeds.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--holdout" in out and "--json-out" in out


# -- D1: degenerate check + all-baselines verdict -----------------------

def test_verdict_32_pattern_is_degenerate():
    # Exactly the #32 pattern: every seed beats EMA (-58.35%, -3.19)
    # on return and Sharpe, three track buy-and-hold (-9.64%), one
    # flat, 0-5 trades. C3 called this "edge"; D1 must not.
    ema = {"total_return_pct": -58.35, "sharpe": -3.190}
    bh = {"total_return_pct": -9.64, "sharpe": -0.047}
    rows = [row(-9.44, -0.041, trades=2), row(-0.05, 0.205, trades=1),
            row(-9.35, -0.039, trades=3), row(0.0, 0.0, trades=0),
            row(-9.13, -0.034, trades=5)]
    summary = evaluate_seeds.summarise_seeds(rows, ema, bh)
    assert summary["verdict"] == "degenerate (constant policy)"
    assert summary["constant_policy_seeds"] == 5
    # Exposure unknown (pre-D1 rows): trade count alone decides.
    for r in rows:
        del r["exposure_pct"]
    assert evaluate_seeds.summarise_seeds(rows, ema, bh)["verdict"] \
        == "degenerate (constant policy)"


def test_constant_policy_exposure_bounds():
    assert evaluate_seeds.is_constant_policy(row(0, trades=50,
                                                 exposure=4.9))
    assert evaluate_seeds.is_constant_policy(row(0, trades=50,
                                                 exposure=95.1))
    assert not evaluate_seeds.is_constant_policy(row(0, trades=50,
                                                     exposure=5.0))
    assert not evaluate_seeds.is_constant_policy(row(0, trades=50,
                                                     exposure=95.0))
    assert evaluate_seeds.is_constant_policy(row(0, trades=9))
    assert not evaluate_seeds.is_constant_policy(row(0, trades=10))


def test_verdict_must_beat_buy_and_hold_and_cash():
    # Beats EMA and cash on both, but not buy-and-hold return: the
    # C3 strawman case. No edge under D1.
    rows = [row(20.0, 0.6)] * 5
    summary = evaluate_seeds.summarise_seeds(rows, EMA, BH)
    assert summary["seeds_beating_ema_return_and_sharpe"] == 5
    assert summary["verdict"] == "no edge"
    # Flat seeds only tie cash (0%, Sharpe 0): never edge, and with
    # real trading counts they are "no edge", not degenerate.
    rows = [row(0.0, 0.0)] * 5
    assert evaluate_seeds.summarise_seeds(rows, EMA, BH)["verdict"] \
        == "no edge"
    # A constant-policy majority overrides even a would-be edge.
    rows = [row(50.0, 1.0, trades=2)] * 3 + [row(50.0, 1.0)] * 2
    assert evaluate_seeds.summarise_seeds(rows, EMA, BH)["verdict"] \
        == "degenerate (constant policy)"
