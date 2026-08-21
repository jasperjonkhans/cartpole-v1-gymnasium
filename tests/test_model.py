from pathlib import Path

import torch

from cartpole_dqn.config import ModelConfig
from cartpole_dqn.model import build_q_network, load_checkpoint


def test_model_has_expected_output_shape() -> None:
    model = build_q_network(4, 2, ModelConfig(hidden_size=16))
    assert model(torch.zeros(3, 4)).shape == (3, 2)


def test_load_checkpoint_supports_legacy_state_dict(tmp_path: Path) -> None:
    original = build_q_network(4, 2, ModelConfig(hidden_size=32))
    checkpoint = tmp_path / "legacy.pth"
    torch.save(original.state_dict(), checkpoint)

    loaded, metadata = load_checkpoint(checkpoint, torch.device("cpu"))

    assert metadata["observation_size"] == 4
    assert metadata["action_count"] == 2
    assert metadata["model_config"]["hidden_size"] == 32
    assert torch.equal(original[0].weight, loaded[0].weight)
