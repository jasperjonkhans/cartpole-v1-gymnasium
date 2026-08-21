from pathlib import Path

import pytest
import torch

from cartpole_dqn.config import ModelConfig, TrainingConfig
from cartpole_dqn.evaluation import evaluate_checkpoint
from cartpole_dqn.tracking import TrackingConfig
from cartpole_dqn.workflows import train_model


def test_train_and_evaluate_checkpoint(tmp_path: Path) -> None:
    result = train_model(
        TrainingConfig(
            total_steps=64,
            batch_size=4,
            replay_capacity=64,
            warmup_steps=4,
            target_update_interval=8,
            log_interval=8,
            rolling_window=2,
            seed=7,
        ),
        ModelConfig(hidden_size=8),
        TrackingConfig(enabled=False),
        output_dir=tmp_path,
        device_name="cpu",
    )

    assert result.checkpoint_path.is_file()
    assert result.summary_path.is_file()
    assert result.device == "cpu"
    checkpoint = torch.load(result.checkpoint_path, weights_only=True)
    assert checkpoint["metrics"] == result.metrics
    assert "step" in checkpoint["metrics"]
    assert "final_metrics" in checkpoint

    evaluation = evaluate_checkpoint(
        result.checkpoint_path,
        episodes=2,
        device_name="cpu",
        seed=7,
    )
    assert len(evaluation.rewards) == 2
    assert evaluation.mean_reward > 0

    with pytest.raises(ValueError, match="checkpoint expects"):
        evaluate_checkpoint(
            result.checkpoint_path,
            env_id="Acrobot-v1",
            episodes=1,
            device_name="cpu",
        )
