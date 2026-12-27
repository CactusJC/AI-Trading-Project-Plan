"""D4: diagnose PPO policy collapse from a finished run's artifacts.

Reads, per seed directory under --runs-dir:
- eval/evaluations.npz (SB3 EvalCallback): validation reward per
  evaluation and at which evaluation the best model was saved;
- tb/ TensorBoard logs, if tensorboard is installed: policy entropy
  (train/entropy_loss) over training;
- checkpoints/: the checkpoint files present.

With --with-exposure (needs stable-baselines3 + cached data) it also
evaluates every checkpoint's exposure_pct/trades on the validation
and test slices via evaluate_ppo.run_policy. Without it, exposure is
reported as unavailable rather than guessed. No holdout data is ever
loaded: slices come from the same chronological split as training,
clamped to the dev end date.

Output is one JSON document (stdout or --json-out) so the Kaggle
notebook can ship it back with the results. This script changes no
training code and trains nothing (brief D4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarise_evaluations(timesteps, results) -> dict:
    """Validation curve summary from EvalCallback arrays.

    ``results`` is (n_evals, n_episodes); SB3 saves the best model on
    the highest mean reward, first occurrence wins ties.
    """
    ts = [int(t) for t in np.asarray(timesteps).ravel()]
    means = [float(r) for r in np.asarray(results, dtype=float).mean(axis=1)]
    if not means:
        return {"evaluations": [], "best_eval_index": None,
                "best_timestep": None, "best_reward": None}
    best = int(np.argmax(means))
    return {
        "evaluations": [{"timestep": t, "mean_reward": r}
                        for t, r in zip(ts, means)],
        "best_eval_index": best,
        "best_timestep": ts[best] if best < len(ts) else None,
        "best_reward": means[best],
        "first_reward": means[0],
        "last_reward": means[-1],
    }


def read_entropy(tb_dir: Path) -> list[dict]:
    """Policy entropy series from TensorBoard logs, [] if unavailable."""
    if not tb_dir.is_dir():
        return []
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    series = []
    for run_dir in sorted(p for p in tb_dir.rglob("*") if p.is_dir()):
        acc = EventAccumulator(str(run_dir))
        try:
            acc.Reload()
            events = acc.Scalars("train/entropy_loss")
        except Exception:
            continue
        series.extend({"step": int(e.step), "entropy_loss": float(e.value)}
                      for e in events)
    return sorted(series, key=lambda d: d["step"])


def current_run_checkpoints(seed_dir: Path) -> list[Path]:
    """Checkpoints from the current run only (Codex P2 on #35).

    train_ppo.py rewrites config.json at the start of every run but
    leaves older checkpoint files in a reused seed directory, so a
    plain glob mixes runs. Keep only checkpoints at least as new as
    config.json (small tolerance for filesystem timestamps); without
    a config, fall back to all checkpoints.
    """
    ckpt_dir = seed_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    models = sorted(ckpt_dir.glob("*.zip"))
    config = seed_dir / "config.json"
    if config.is_file():
        start = config.stat().st_mtime - 60
        models = [p for p in models if p.stat().st_mtime >= start]
    return models


def checkpoint_exposures(seed_dir: Path, args) -> list[dict]:
    """Exposure/trades per checkpoint on validation and test slices."""
    from stable_baselines3 import PPO

    from evaluate_ppo import run_policy
    from trading_ai_project.rl.common import load_data, split_time_series

    df = load_data(args.symbol, args.interval, args.start, args.end,
                   args.cache_dir)
    _train, val_df, test_df = split_time_series(df)
    out = []
    models = current_run_checkpoints(seed_dir)
    best = seed_dir / "best" / "best_model.zip"
    if best.is_file():
        models.append(best)
    for path in models:
        model = PPO.load(str(path), device="cpu")
        row = {"checkpoint": path.name}
        eval_args = argparse.Namespace(
            fee_bps=10.0, slippage_bps=5.0, initial=10_000.0,
            allow_short=False)
        for name, slice_df in (("validation", val_df), ("test", test_df)):
            equity, info = run_policy(model, slice_df, eval_args)
            row[name] = {
                "exposure_pct": info.get("exposure_pct"),
                "num_trades": info.get("trades"),
                "total_return_pct": float(
                    (equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0)}
        out.append(row)
    return out


def diagnose_seed(seed_dir: Path, args) -> dict:
    result: dict = {"seed_dir": seed_dir.name}
    npz_path = seed_dir / "eval" / "evaluations.npz"
    if npz_path.is_file():
        with np.load(npz_path) as data:
            result["validation"] = summarise_evaluations(
                data["timesteps"], data["results"])
    else:
        result["validation"] = None
    result["entropy"] = read_entropy(seed_dir / "tb")
    result["checkpoints"] = [p.name for p in
                             current_run_checkpoints(seed_dir)]
    if getattr(args, "with_exposure", False):
        result["checkpoint_exposure"] = checkpoint_exposures(seed_dir, args)
    else:
        result["checkpoint_exposure"] = None
    config = seed_dir / "config.json"
    if config.is_file():
        cfg = json.loads(config.read_text())
        result["reward_mode"] = cfg.get("reward", "absolute")
        result["ent_coef"] = cfg.get("ent_coef")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs/ppo")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--with-exposure", action="store_true",
                    help="also evaluate checkpoint exposure on the "
                         "validation/test slices (needs SB3 + data)")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--cache-dir", default="data/cache")
    args = ap.parse_args(argv)
    runs = Path(args.runs_dir)
    seeds = sorted(p for p in runs.glob("seed_*") if p.is_dir())
    report = {"runs_dir": str(runs),
              "seeds": [diagnose_seed(p, args) for p in seeds]}
    text = json.dumps(report, indent=2, default=str)
    if args.json_out:
        Path(args.json_out).write_text(text)
        print(f"Wrote {args.json_out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
