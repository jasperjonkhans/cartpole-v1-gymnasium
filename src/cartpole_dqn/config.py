from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Shape of the Q-network."""

    hidden_size: int = 64

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

    def as_params(self) -> dict[str, Any]:
        return {f"model.{key}": value for key, value in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """All inputs that make a training run reproducible."""

    env_id: str = "CartPole-v1"
    total_steps: int = 8_192
    batch_size: int = 128
    replay_capacity: int = 20_000
    warmup_steps: int = 1_000
    learning_rate: float = 5e-4
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    target_update_interval: int = 250
    seed: int = 42
    log_interval: int = 100
    rolling_window: int = 20

    def __post_init__(self) -> None:
        positive_ints = {
            "total_steps": self.total_steps,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
            "warmup_steps": self.warmup_steps,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "target_update_interval": self.target_update_interval,
            "log_interval": self.log_interval,
            "rolling_window": self.rolling_window,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if self.warmup_steps < self.batch_size:
            raise ValueError("warmup_steps must be at least batch_size")
        if self.warmup_steps > self.replay_capacity:
            raise ValueError("warmup_steps must not exceed replay_capacity")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError(
                "epsilon values must satisfy 0 <= epsilon_end <= epsilon_start <= 1"
            )
        if not self.env_id:
            raise ValueError("env_id must not be empty")

    def as_params(self) -> dict[str, Any]:
        return {f"training.{key}": value for key, value in asdict(self).items()}
