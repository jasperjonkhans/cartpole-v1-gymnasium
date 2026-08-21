from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from cartpole_dqn.config import ModelConfig, TrainingConfig
from cartpole_dqn.evaluation import evaluate_checkpoint
from cartpole_dqn.remote import RemoteExecutionConfig, RemoteExecutor
from cartpole_dqn.tracking import TrackingConfig
from cartpole_dqn.workflows import train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cartpole-dqn",
        description="Train, evaluate, track, and remotely execute a CartPole DQN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train",
        help="Train a model and save a checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_training_options(train_parser)
    _add_tracking_options(
        train_parser,
        tracking_uri_default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train_parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        aliases=["play"],
        help="Evaluate a checkpoint for a finite number of episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    evaluate_parser.add_argument("--model", "--path", dest="model", type=Path, required=True)
    evaluate_parser.add_argument(
        "--env-id",
        help="Override the environment stored in the checkpoint.",
    )
    evaluate_parser.add_argument("--episodes", type=int, default=10)
    evaluate_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluate_parser.add_argument("--seed", type=int, default=42)
    render_group = evaluate_parser.add_mutually_exclusive_group()
    render_group.add_argument("--render", action="store_true")
    render_group.add_argument("--record-video", action="store_true")
    evaluate_parser.add_argument("--video-dir", type=Path, default=Path("videos"))

    remote_parser = subparsers.add_parser(
        "remote-train",
        help="Sync this repository over SSH and train on a CUDA host.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_training_options(remote_parser)
    _add_tracking_options(remote_parser, tracking_uri_default=None)
    remote_parser.add_argument(
        "--host",
        default=os.getenv("CARTPOLE_REMOTE_HOST"),
        help="SSH target, for example gpu-user@gpu.example.org.",
    )
    remote_parser.add_argument(
        "--remote-root",
        default=os.getenv(
            "CARTPOLE_REMOTE_ROOT",
            ".cache/cartpole-dqn/runs",
        ),
    )
    remote_parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Repository directory synchronized to the CUDA host.",
    )
    remote_parser.add_argument(
        "--identity-file",
        type=Path,
        default=(
            Path(os.environ["CARTPOLE_REMOTE_IDENTITY_FILE"])
            if "CARTPOLE_REMOTE_IDENTITY_FILE" in os.environ
            else None
        ),
    )
    remote_parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("CARTPOLE_REMOTE_PORT", "22")),
    )
    remote_parser.add_argument(
        "--local-output-dir",
        type=Path,
        default=Path("artifacts/remote"),
    )
    remote_parser.add_argument(
        "--remote-python",
        default=os.getenv("CARTPOLE_REMOTE_PYTHON", "3.12"),
        help="Python version used by uv in the isolated remote environment.",
    )
    remote_parser.add_argument(
        "--torch-index-url",
        default=os.getenv("CARTPOLE_TORCH_INDEX_URL"),
        help="Optional CUDA wheel index, e.g. https://download.pytorch.org/whl/cu128.",
    )
    remote_parser.add_argument("--no-sync-back", action="store_true")
    remote_parser.add_argument(
        "--cleanup-remote",
        action="store_true",
        help="Delete the isolated remote run directory after a successful download.",
    )
    remote_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print SSH/rsync commands without executing them.",
    )
    return parser


def _add_training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--steps", type=int, default=8_192)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-capacity", type=int, default=20_000)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=10_000)
    parser.add_argument("--target-update-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=64)


def _add_tracking_options(
    parser: argparse.ArgumentParser,
    *,
    tracking_uri_default: str | None,
) -> None:
    parser.add_argument("--mlflow-tracking-uri", default=tracking_uri_default)
    parser.add_argument("--mlflow-experiment", default="cartpole-dqn")
    parser.add_argument("--run-name")
    parser.add_argument("--no-mlflow", action="store_true")


def _training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        env_id=args.env_id,
        total_steps=args.steps,
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        target_update_interval=args.target_update_interval,
        seed=args.seed,
        log_interval=args.log_interval,
        rolling_window=args.rolling_window,
    )


def _tracking_config(args: argparse.Namespace) -> TrackingConfig:
    return TrackingConfig(
        enabled=not args.no_mlflow,
        tracking_uri=args.mlflow_tracking_uri,
        experiment_name=args.mlflow_experiment,
        run_name=args.run_name,
    )


def _remote_train_arguments(args: argparse.Namespace) -> list[str]:
    options = [
        ("--env-id", args.env_id),
        ("--steps", args.steps),
        ("--batch-size", args.batch_size),
        ("--replay-capacity", args.replay_capacity),
        ("--warmup-steps", args.warmup_steps),
        ("--learning-rate", args.learning_rate),
        ("--gamma", args.gamma),
        ("--epsilon-start", args.epsilon_start),
        ("--epsilon-end", args.epsilon_end),
        ("--epsilon-decay-steps", args.epsilon_decay_steps),
        ("--target-update-interval", args.target_update_interval),
        ("--seed", args.seed),
        ("--log-interval", args.log_interval),
        ("--rolling-window", args.rolling_window),
        ("--hidden-size", args.hidden_size),
        ("--mlflow-experiment", args.mlflow_experiment),
    ]
    tokens = [str(item) for pair in options for item in pair]
    if args.run_name:
        tokens.extend(["--run-name", args.run_name])
    if args.mlflow_tracking_uri:
        tokens.extend(["--mlflow-tracking-uri", args.mlflow_tracking_uri])
    if args.no_mlflow:
        tokens.append("--no-mlflow")
    return tokens


def run(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "train":
            result = train_model(
                _training_config(args),
                ModelConfig(hidden_size=args.hidden_size),
                _tracking_config(args),
                output_dir=args.output_dir,
                device_name=args.device,
            )
            print(
                json.dumps(
                    {
                        "run_id": result.run_id,
                        "device": result.device,
                        "checkpoint": str(result.checkpoint_path),
                        "summary": str(result.summary_path),
                        "metrics": result.metrics,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command in {"evaluate", "play"}:
            result = evaluate_checkpoint(
                args.model,
                env_id=args.env_id,
                episodes=args.episodes,
                device_name=args.device,
                seed=args.seed,
                render=args.render,
                record_video=args.record_video,
                video_dir=args.video_dir,
            )
            print(
                json.dumps(
                    {
                        "episodes": len(result.rewards),
                        "mean_reward": result.mean_reward,
                        "rewards": result.rewards,
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "remote-train":
            if not args.host:
                raise ValueError(
                    "--host is required (or set CARTPOLE_REMOTE_HOST)"
                )
            if not args.no_mlflow and not args.mlflow_tracking_uri:
                raise ValueError(
                    "remote MLflow requires --mlflow-tracking-uri for a shared server; "
                    "otherwise pass --no-mlflow"
                )
            remote_config = RemoteExecutionConfig(
                host=args.host,
                remote_root=args.remote_root,
                port=args.port,
                identity_file=args.identity_file,
                local_output_dir=args.local_output_dir,
                remote_python=args.remote_python,
                torch_index_url=args.torch_index_url,
                sync_back=not args.no_sync_back,
                cleanup_remote=args.cleanup_remote,
            )
            result = RemoteExecutor(args.project_dir, remote_config).run(
                _remote_train_arguments(args),
                dry_run=args.dry_run,
            )
            print(
                json.dumps(
                    {
                        "run_id": result.run_id,
                        "remote_workspace": result.remote_workspace,
                        "local_run_dir": str(result.local_run_dir),
                        "dry_run": args.dry_run,
                    },
                    indent=2,
                )
            )
            return 0
    except (
        TypeError,
        ValueError,
        RuntimeError,
        FileNotFoundError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    return 2


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
