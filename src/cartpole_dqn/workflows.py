from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import torch

from cartpole_dqn.config import ModelConfig, TrainingConfig
from cartpole_dqn.model import build_q_network, resolve_device
from cartpole_dqn.tracking import TrackingConfig, create_tracker
from cartpole_dqn.trainer import DQNTrainer


@dataclass(frozen=True, slots=True)
class TrainRunResult:
    checkpoint_path: Path
    summary_path: Path
    run_id: str
    metrics: dict[str, float]
    device: str


def _local_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"local-{timestamp}-{uuid4().hex[:8]}"


def train_model(
    training: TrainingConfig,
    model_config: ModelConfig,
    tracking: TrackingConfig,
    *,
    output_dir: str | Path,
    device_name: str = "auto",
) -> TrainRunResult:
    """Run training, persist a portable checkpoint, and track the run."""

    device = resolve_device(device_name)
    torch.manual_seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)
    env = gym.make(training.env_id)
    observation_shape = env.observation_space.shape
    action_count = getattr(env.action_space, "n", None)
    if not observation_shape or len(observation_shape) != 1 or action_count is None:
        env.close()
        raise ValueError("the environment must have vector observations and discrete actions")

    model = build_q_network(
        int(observation_shape[0]),
        int(action_count),
        model_config,
    )
    trainer = DQNTrainer(env, model, training, device)
    target_dir = Path(output_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    tracker = create_tracker(tracking)
    try:
        with tracker:
            tracker.log_params(
                {
                    **training.as_params(),
                    **model_config.as_params(),
                    "runtime.device": str(device),
                    "runtime.torch_version": torch.__version__,
                }
            )
            training_result = trainer.train(tracker.log_metrics)
            model.load_state_dict(training_result.best_state_dict)
            run_id = tracker.run_id or _local_run_id()
            checkpoint_path = target_dir / f"checkpoint-{run_id}.pt"
            summary_path = target_dir / f"summary-{run_id}.json"

            checkpoint = {
                "format_version": 1,
                "model_state_dict": training_result.best_state_dict,
                "model_config": asdict(model_config),
                "training_config": asdict(training),
                "observation_size": int(observation_shape[0]),
                "action_count": int(action_count),
                "metrics": training_result.best_metrics,
                "final_metrics": training_result.final_metrics,
                "run_id": run_id,
            }
            torch.save(checkpoint, checkpoint_path)
            summary = {
                "run_id": run_id,
                "checkpoint": checkpoint_path.name,
                "device": str(device),
                "metrics": training_result.best_metrics,
                "final_metrics": training_result.final_metrics,
                "episodes": training_result.episodes,
            }
            summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            tracker.log_metrics(training_result.final_metrics, training.total_steps)
            tracker.log_metrics(
                {
                    f"best_{name}": value
                    for name, value in training_result.best_metrics.items()
                },
                int(training_result.best_metrics["step"]),
            )
            tracker.log_artifact(checkpoint_path, artifact_path="checkpoints")
            tracker.log_artifact(summary_path, artifact_path="reports")
            tracker.log_model(model)
    finally:
        env.close()

    return TrainRunResult(
        checkpoint_path=checkpoint_path,
        summary_path=summary_path,
        run_id=run_id,
        metrics=training_result.best_metrics,
        device=str(device),
    )
