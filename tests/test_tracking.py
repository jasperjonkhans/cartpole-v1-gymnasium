from pathlib import Path

import pytest
import torch

from cartpole_dqn.tracking import MLflowTracker, TrackingConfig


def test_mlflow_tracker_records_params_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    tracker = MLflowTracker(
        TrackingConfig(
            tracking_uri=tracking_uri,
            experiment_name="test-experiment",
            run_name="test-run",
        )
    )

    with tracker:
        tracker.log_params({"training.seed": 42})
        tracker.log_metrics({"episode_reward": 10.0}, step=3)
        tracker.log_model(
            torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
        )
        run_id = tracker.run_id

    assert run_id is not None
    run = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri).get_run(run_id)
    assert run.data.params["training.seed"] == "42"
    assert run.data.metrics["episode_reward"] == 10.0
