#!/usr/bin/env python3
"""Train a PPO agent on the honest TradingEnv (Stable-Baselines3).

Examples:
    pip install -r requirements-rl.txt
    python train_ppo.py                              # BTCUSDT 15m, 2020-2025
    python train_ppo.py --interval 5m --timesteps 2000000 --seeds 0 1 2
    python train_ppo.py --interval 1h --n-envs 8 --out-dir runs/btc_1h

Data: Binance public archive (no API key, no live trading). The series is
split chronologically into train/validation/test; the test slice is never
seen during training or model selection — evaluate it afterwards with
evaluate_ppo.py. Train several seeds: a single run proves nothing.

Timeframe: 15m by default (~210k bars for 2020-2025). 1m is ~3.15M bars
of mostly noise where fees/slippage eat any edge, and training crawls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trading_ai_project.rl.common import INTERVALS, load_data, split_time_series
from trading_ai_project.rl.env import TradingEnv
from trading_ai_project.rl.features import FEATURE_NAMES, FEATURE_VERSION


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="15m", choices=INTERVALS,
                    help="bar interval (default 15m; 1m is noisy and slow)")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--timesteps", type=int, default=1_000_000,
                    help="training steps per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="train one model per seed, e.g. --seeds 0 1 2")
    ap.add_argument("--n-envs", type=int, default=8,
                    help="parallel environments (CPU cores help here)")
    ap.add_argument("--vec-env", choices=("auto", "dummy", "subproc"),
                    default="auto")
    ap.add_argument("--episode-length", type=int, default=2_016,
                    help="bars per episode (2016 = ~21 days at 15m)")
    ap.add_argument("--fee-bps", type=float, default=10.0)
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--allow-short", action="store_true",
                    help="allow short positions (default long/flat only)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=2_048)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--reward", choices=("absolute", "excess"),
                    default="absolute",
                    help="absolute: equity log-return (default, earlier "
                         "runs). excess (brief D5): minus market log "
                         "return over the same bar, so always-long "
                         "earns ~0 and only timing pays. Saved in "
                         "config.json; evaluation metrics unchanged.")
    ap.add_argument("--eval-freq", type=int, default=50_000,
                    help="validation evaluation + checkpoint every N total "
                         "timesteps (summed over all parallel envs)")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out-dir", default="runs/ppo")
    return ap.parse_args(argv)


def require_sb3():
    try:
        import gymnasium  # noqa: F401
        import stable_baselines3  # noqa: F401
    except ImportError:
        sys.exit(
            "stable-baselines3/gymnasium not installed. Install with:\n"
            "    pip install -r requirements-rl.txt\n"
            "(CPU-only torch is enough; see the note in that file.)")


_USE_ARG_EPISODE_LENGTH = object()


def make_env(df, args, seed: int, rank: int, random_start: bool = True,
             episode_length=_USE_ARG_EPISODE_LENGTH):
    """Env factory; episode_length=None means the full slice (validation)."""
    def _init():
        env = TradingEnv(
            df, fee_bps=args.fee_bps, slippage_bps=args.slippage_bps,
            episode_length=(args.episode_length
                            if episode_length is _USE_ARG_EPISODE_LENGTH
                            else episode_length),
            allow_short=args.allow_short, random_start=random_start,
            reward_scale=args.reward_scale,
            reward_mode=getattr(args, "reward", "absolute"))
        env.reset(seed=seed + rank)
        return env
    return _init


def callback_freq(total_steps: int, n_envs: int) -> int:
    """Convert a frequency in total timesteps to SB3 callback calls.

    SB3's EvalCallback/CheckpointCallback count *calls*, and each call is
    one step of the vectorised env, i.e. `n_envs` timesteps. Without this
    conversion `--eval-freq 50000` with 16 envs would evaluate only every
    800k timesteps — once per 1M-step run, so "best model" selection on
    validation would effectively never happen.
    """
    return max(total_steps // max(n_envs, 1), 1)


def tensorboard_dir(out: Path) -> str | None:
    """TensorBoard log dir, or None (with a warning) if not installed.

    SB3 raises ImportError inside model.learn() when tensorboard_log is set
    but tensorboard is missing; logging is optional, training is not.
    """
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        print("WARNING: tensorboard not installed; training without "
              "TensorBoard logs (pip install -r requirements-rl.txt).")
        return None
    return str(out / "tb")


def remove_stale_models(out: Path) -> None:
    """Delete model files from a previous run in this seed directory.

    config.json is (re)written before training so checkpoints carry the
    current FEATURE_VERSION. Without this cleanup, a stale best/final
    model from an older run would sit next to the new config and be
    accepted as current-version if training exits before replacing it.
    """
    for stale in (out / "best" / "best_model.zip",
                  out / "final_model.zip"):
        if stale.is_file():
            stale.unlink()
            print(f"Removed stale model from previous run: {stale}")


def train_one_seed(args, train_df, val_df, seed: int) -> Path:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    out = Path(args.out_dir) / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    vec_cls = (SubprocVecEnv if args.vec_env == "subproc" or
               (args.vec_env == "auto" and args.n_envs > 1) else DummyVecEnv)

    train_env = make_vec_env(
        lambda: Monitor(make_env(train_df, args, seed, 0)()),
        n_envs=args.n_envs, seed=seed, vec_env_cls=vec_cls)
    # Deterministic validation: full validation slice, no random starts.
    # episode_length=None = run to the end of the slice (after warm-up);
    # len(val_df) would exceed the bars usable after warm-up.
    val_env = DummyVecEnv([lambda: Monitor(make_env(
        val_df, args, seed, 0, random_start=False,
        episode_length=None)())])

    model = PPO(
        "MlpPolicy", train_env, seed=seed, verbose=1,
        learning_rate=args.lr, n_steps=args.n_steps,
        batch_size=args.batch_size, gamma=args.gamma,
        ent_coef=args.ent_coef, device="cpu",
        tensorboard_log=tensorboard_dir(out))
    freq = callback_freq(args.eval_freq, args.n_envs)
    callbacks = [
        # The validation rollout is deterministic (full slice, fixed start,
        # deterministic policy), so extra episodes would only repeat the
        # exact same run: one episode is enough.
        EvalCallback(val_env, best_model_save_path=str(out / "best"),
                     log_path=str(out / "eval"), eval_freq=freq,
                     n_eval_episodes=1, deterministic=True, render=False),
        CheckpointCallback(save_freq=freq,
                           save_path=str(out / "checkpoints"),
                           name_prefix="ppo"),
    ]
    n_evals = args.timesteps // (freq * args.n_envs)
    print(f"\n=== seed {seed}: {args.timesteps:,} timesteps, "
          f"{args.n_envs} envs -> {out} ===")
    print(f"Validation + checkpoint every {freq * args.n_envs:,} timesteps "
          f"(~{n_evals} evaluations this run)")
    if n_evals < 3:
        print("WARNING: fewer than 3 validation evaluations; 'best' model "
              "selection is barely meaningful. Lower --eval-freq or raise "
              "--timesteps.")
    # Write config before training so even a crashed run's checkpoints
    # carry the feature version the evaluators check — but first remove
    # stale models, or they would inherit the new version unearned.
    remove_stale_models(out)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "seed": seed, "feature_version": FEATURE_VERSION,
         "feature_names": FEATURE_NAMES}, indent=2, default=str))
    model.learn(total_timesteps=args.timesteps, callback=callbacks)
    model.save(out / "final_model")
    train_env.close()
    val_env.close()
    print(f"Saved {out}/final_model.zip (best-on-validation in {out}/best/)")
    return out


def main(argv=None) -> None:
    args = parse_args(argv)
    require_sb3()
    df = load_data(args.symbol, args.interval, args.start, args.end,
                   args.cache_dir)
    train_df, val_df, _test_df = split_time_series(df)
    for seed in args.seeds:
        train_one_seed(args, train_df, val_df, seed)
    print("\nDone. Evaluate out-of-sample with:")
    print(f"  python evaluate_ppo.py --model {args.out_dir}/seed_"
          f"{args.seeds[0]}/best/best_model.zip --interval {args.interval}")


if __name__ == "__main__":
    main()
