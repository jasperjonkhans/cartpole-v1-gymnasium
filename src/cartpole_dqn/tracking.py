from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import torch
from torch import nn


class RunTracker(Protocol):
    @property
    def run_id(self) -> str | None: ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], step: int) -> None: ...

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None: ...

    def log_model(self, model: nn.Module) -> None: ...


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str | None = "sqlite:///mlflow.db"
    experiment_name: str = "cartpole-dqn"
    run_name: str | None = None


class NullTracker:
    """No-op adapter used when tracking is explicitly disabled."""

    @property
    def run_id(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def log_params(self, params: dict[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        return None

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        return None

    def log_model(self, model: nn.Module) -> None:
        return None


class MLflowTracker:
    """MLflow adapter; the training module does not depend on MLflow directly."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._run_id: str | None = None
        self._mlflow: Any = None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def __enter__(self) -> Self:
        import mlflow

        self._mlflow = mlflow
        if self.config.tracking_uri:
            mlflow.set_tracking_uri(self.config.tracking_uri)
        mlflow.set_experiment(self.config.experiment_name)
        active_run = mlflow.start_run(run_name=self.config.run_name)
        self._run_id = active_run.info.run_id
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        status = "FAILED" if exc_type is not None else "FINISHED"
        self._mlflow.end_run(status=status)

    def log_params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self._mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_model(self, model: nn.Module) -> None:
        from mlflow.models.signature import ModelSignature
        from mlflow.types import Schema, TensorSpec

        linear_layers = [
            module for module in model.modules() if isinstance(module, nn.Linear)
        ]
        if not linear_layers:
            raise TypeError("MLflow model logging requires at least one linear layer")
        first_linear, last_linear = linear_layers[0], linear_layers[-1]
        parameter = next(model.parameters())
        input_example = torch.zeros(
            (1, first_linear.in_features),
            dtype=parameter.dtype,
            device=parameter.device,
        )
        numpy_dtype = input_example.detach().cpu().numpy().dtype
        signature = ModelSignature(
            inputs=Schema(
                [TensorSpec(numpy_dtype, (-1, first_linear.in_features))]
            ),
            outputs=Schema(
                [TensorSpec(numpy_dtype, (-1, last_linear.out_features))]
            ),
        )
        self._mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=input_example,
            serialization_format="pt2",
            signature=signature,
        )


def create_tracker(config: TrackingConfig) -> RunTracker:
    if not config.enabled:
        return NullTracker()
    return MLflowTracker(config)
