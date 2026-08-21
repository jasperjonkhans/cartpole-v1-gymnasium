import pytest

from cartpole_dqn.config import ModelConfig, TrainingConfig


def test_training_config_rejects_an_invalid_replay_buffer() -> None:
    with pytest.raises(ValueError, match="replay_capacity"):
        TrainingConfig(batch_size=32, replay_capacity=16, warmup_steps=16)


def test_model_config_rejects_non_positive_hidden_size() -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        ModelConfig(hidden_size=0)
