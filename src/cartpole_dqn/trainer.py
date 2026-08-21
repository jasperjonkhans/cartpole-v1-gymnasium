from __future__ import annotations

import copy
import math
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from cartpole_dqn.config import TrainingConfig

MetricCallback = Callable[[dict[str, float], int], None]


@dataclass(frozen=True, slots=True)
class TrainingResult:
    best_state_dict: dict[str, torch.Tensor]
    best_metrics: dict[str, float]
    final_metrics: dict[str, float]
    episodes: int


class ReplayBuffer:
    """Fixed-size transition storage with one batched sampling interface."""

    def __init__(self, capacity: int, observation_size: int, seed: int) -> None:
        self.capacity = capacity
        self._states = np.empty((capacity, observation_size), dtype=np.float32)
        self._actions = np.empty(capacity, dtype=np.int64)
        self._next_states = np.empty((capacity, observation_size), dtype=np.float32)
        self._rewards = np.empty(capacity, dtype=np.float32)
        self._terminals = np.empty(capacity, dtype=np.float32)
        self._size = 0
        self._position = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        reward: float,
        terminated: bool,
    ) -> None:
        index = self._position
        self._states[index] = state
        self._actions[index] = action
        self._next_states[index] = next_state
        self._rewards[index] = reward
        self._terminals[index] = float(terminated)
        self._position = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        if batch_size > self._size:
            raise ValueError("cannot sample more transitions than the buffer contains")
        indices = self._rng.choice(self._size, size=batch_size, replace=False)
        return (
            torch.as_tensor(self._states[indices], device=device),
            torch.as_tensor(self._actions[indices], device=device),
            torch.as_tensor(self._next_states[indices], device=device),
            torch.as_tensor(self._rewards[indices], device=device),
            torch.as_tensor(self._terminals[indices], device=device),
        )


class DQNTrainer:
    """Own the complete DQN optimization loop behind a small training interface."""

    def __init__(
        self,
        env: gym.Env,
        policy_network: nn.Module,
        config: TrainingConfig,
        device: torch.device,
    ) -> None:
        observation_shape = env.observation_space.shape
        if not observation_shape or len(observation_shape) != 1:
            raise ValueError("DQNTrainer requires a one-dimensional observation space")
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("DQNTrainer requires a discrete action space")

        self.env = env
        self.config = config
        self.device = device
        self.policy_network = policy_network.to(device)
        self.target_network = copy.deepcopy(policy_network).to(device).eval()
        self.buffer = ReplayBuffer(
            config.replay_capacity,
            int(observation_shape[0]),
            config.seed,
        )
        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=config.learning_rate,
        )
        self.loss_function = nn.SmoothL1Loss()
        self._rng = np.random.default_rng(config.seed)

    def _epsilon(self, step: int) -> float:
        progress = math.exp(-step / self.config.epsilon_decay_steps)
        return self.config.epsilon_end + (
            self.config.epsilon_start - self.config.epsilon_end
        ) * progress

    def _select_action(self, state: np.ndarray, epsilon: float) -> int:
        if self._rng.random() < epsilon:
            return int(self.env.action_space.sample())
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.policy_network(state_tensor).argmax(dim=1).item())

    def _optimize(self) -> float:
        states, actions, next_states, rewards, terminals = self.buffer.sample(
            self.config.batch_size,
            self.device,
        )
        selected_q_values = self.policy_network(states).gather(
            1,
            actions.unsqueeze(1),
        ).squeeze(1)
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1).values
            expected_q_values = rewards + (
                1.0 - terminals
            ) * self.config.gamma * next_q_values

        loss = self.loss_function(selected_q_values, expected_q_values)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item())

    def train(self, on_metrics: MetricCallback | None = None) -> TrainingResult:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        self.env.action_space.seed(self.config.seed)

        state, _ = self.env.reset(seed=self.config.seed)
        state = np.asarray(state, dtype=np.float32)
        episode_reward = 0.0
        episode_length = 0
        episodes = 0
        rewards: deque[float] = deque(maxlen=self.config.rolling_window)
        best_score = float("-inf")
        best_state = self._cpu_state_dict()
        best_metrics: dict[str, float] = {}
        last_loss = float("nan")
        epsilon = self.config.epsilon_start

        for step in range(1, self.config.total_steps + 1):
            epsilon = self._epsilon(step - 1)
            action = self._select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            next_state = np.asarray(next_state, dtype=np.float32)
            self.buffer.add(state, action, next_state, float(reward), terminated)

            state = next_state
            episode_reward += float(reward)
            episode_length += 1

            if len(self.buffer) >= self.config.warmup_steps:
                last_loss = self._optimize()

            if step % self.config.target_update_interval == 0:
                self.target_network.load_state_dict(self.policy_network.state_dict())

            if terminated or truncated:
                episodes += 1
                rewards.append(episode_reward)
                rolling_reward = float(np.mean(rewards))
                episode_metrics = {
                    "episode_reward": episode_reward,
                    "episode_length": float(episode_length),
                    "rolling_reward": rolling_reward,
                    "epsilon": epsilon,
                }
                if not math.isnan(last_loss):
                    episode_metrics["loss"] = last_loss
                if rolling_reward > best_score:
                    best_score = rolling_reward
                    best_state = self._cpu_state_dict()
                    best_metrics = {**episode_metrics, "step": float(step)}
                if on_metrics is not None:
                    on_metrics(episode_metrics, step)
                state, _ = self.env.reset()
                state = np.asarray(state, dtype=np.float32)
                episode_reward = 0.0
                episode_length = 0

            if on_metrics is not None and step % self.config.log_interval == 0:
                step_metrics = {"epsilon": epsilon}
                if not math.isnan(last_loss):
                    step_metrics["loss"] = last_loss
                on_metrics(step_metrics, step)

        if best_score == float("-inf"):
            best_state = self._cpu_state_dict()
        final_rolling_reward = float(np.mean(rewards)) if rewards else episode_reward
        final_metrics = {
            "episodes": float(episodes),
            "rolling_reward": final_rolling_reward,
            "epsilon": epsilon,
        }
        if not math.isnan(last_loss):
            final_metrics["loss"] = last_loss
        if not best_metrics:
            best_metrics = {
                **final_metrics,
                "episode_reward": episode_reward,
                "episode_length": float(episode_length),
                "step": float(self.config.total_steps),
            }
        return TrainingResult(best_state, best_metrics, final_metrics, episodes)

    def _cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in self.policy_network.state_dict().items()
        }
