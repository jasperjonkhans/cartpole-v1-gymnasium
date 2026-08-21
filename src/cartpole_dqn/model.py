from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from cartpole_dqn.config import ModelConfig


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto`` and fail early when requested CUDA is unavailable."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is false. "
            "Install a CUDA-enabled PyTorch build and check the NVIDIA driver."
        )
    return torch.device(requested)


def build_q_network(
    observation_size: int,
    action_count: int,
    config: ModelConfig,
) -> nn.Sequential:
    if observation_size <= 0 or action_count <= 0:
        raise ValueError("observation_size and action_count must be positive")
    return nn.Sequential(
        nn.Linear(observation_size, config.hidden_size),
        nn.ReLU(),
        nn.Linear(config.hidden_size, config.hidden_size),
        nn.ReLU(),
        nn.Linear(config.hidden_size, action_count),
    )


def _infer_shape(state_dict: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    linear_weights = [
        value
        for key, value in state_dict.items()
        if key.endswith("weight") and value.ndim == 2
    ]
    if len(linear_weights) < 2:
        raise ValueError("checkpoint does not contain the expected linear layers")
    return (
        int(linear_weights[0].shape[1]),
        int(linear_weights[-1].shape[0]),
        int(linear_weights[0].shape[0]),
    )


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[nn.Sequential, dict[str, Any]]:
    """Load new checkpoints and legacy plain state-dict ``.pth`` files."""

    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must contain a dictionary")

    if "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        metadata = dict(payload)
    else:
        state_dict = payload
        metadata = {}

    if not isinstance(state_dict, dict):
        raise TypeError("checkpoint model_state_dict must be a dictionary")

    observation_size, action_count, inferred_hidden = _infer_shape(state_dict)
    model_data = metadata.get("model_config", {})
    hidden_size = int(model_data.get("hidden_size", inferred_hidden))
    model = build_q_network(
        observation_size,
        action_count,
        ModelConfig(hidden_size=hidden_size),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    metadata.setdefault("observation_size", observation_size)
    metadata.setdefault("action_count", action_count)
    metadata.setdefault("model_config", {"hidden_size": hidden_size})
    return model, metadata
