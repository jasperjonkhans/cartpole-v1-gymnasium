from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

from cartpole_dqn.model import load_checkpoint, resolve_device


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    rewards: tuple[float, ...]

    @property
    def mean_reward(self) -> float:
        return float(np.mean(self.rewards))


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    env_id: str | None = None,
    episodes: int = 10,
    device_name: str = "auto",
    seed: int = 42,
    render: bool = False,
    record_video: bool = False,
    video_dir: str | Path = "videos",
) -> EvaluationResult:
    """Evaluate a checkpoint for a finite, script-friendly number of episodes."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if render and record_video:
        raise ValueError("render and record_video cannot be enabled together")

    device = resolve_device(device_name)
    model, metadata = load_checkpoint(checkpoint_path, device)
    training_metadata = metadata.get("training_config", {})
    checkpoint_env_id = training_metadata.get("env_id", "CartPole-v1")
    selected_env_id = env_id or checkpoint_env_id
    render_mode = "rgb_array" if record_video else "human" if render else None
    env = gym.make(selected_env_id, render_mode=render_mode)

    observation_shape = env.observation_space.shape
    action_count = getattr(env.action_space, "n", None)
    expected_observations = metadata.get("observation_size")
    expected_actions = metadata.get("action_count")
    actual_observations = observation_shape[0] if observation_shape else None
    if actual_observations != expected_observations or action_count != expected_actions:
        env.close()
        raise ValueError(
            f"checkpoint expects observations/actions "
            f"{expected_observations}/{expected_actions}, but {selected_env_id} provides "
            f"{actual_observations}/{action_count}"
        )

    if record_video:
        target = Path(video_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        env = RecordVideo(
            env,
            video_folder=str(target),
            name_prefix="cartpole-eval",
            episode_trigger=lambda _: True,
        )

    rewards: list[float] = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                state_tensor = torch.as_tensor(
                    state,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0)
                with torch.no_grad():
                    action = int(model(state_tensor).argmax(dim=1).item())
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
            rewards.append(total_reward)
    finally:
        env.close()

    return EvaluationResult(tuple(rewards))
