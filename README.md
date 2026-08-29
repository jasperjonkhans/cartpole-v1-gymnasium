# CartPole-v1 DQN

A reproducible Deep Q-Network for Gymnasium CartPole with:

- CPU/CUDA training with correct device handling
- MLflow tracking for parameters, metrics, checkpoints, and the PyTorch model
- An installable CLI for training and evaluation
- An SSH + rsync workflow for training on a remote CUDA server

## Installation

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and `ssh` and `rsync` for remote runs.

```bash
uv sync
uv run cartpole-dqn --help
```

## Train locally

```bash
uv run cartpole-dqn train \
  --steps 8192 \
  --device auto \
  --output-dir artifacts
```

`--device auto` uses CUDA when the installed PyTorch version and driver provide CUDA; otherwise, it uses the CPU. `--device cuda` intentionally aborts if CUDA is unavailable.

The command creates the following under `artifacts/`:

- `checkpoint-<run-id>.pt`: weights plus model and training configuration
- `summary-<run-id>.json`: run ID, device, and final metrics

All hyperparameters can be controlled through `cartpole-dqn train --help`.

## MLflow

MLflow is enabled by default. Run metadata is stored in `./mlflow.db`, and artifacts are stored under `./mlruns`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

A central tracking server can be configured through an option or environment variable:

```bash
export MLFLOW_TRACKING_URI=https://mlflow.example.org
uv run cartpole-dqn train --mlflow-experiment cartpole-cuda --run-name baseline
```

Without tracking:

```bash
uv run cartpole-dqn train --no-mlflow
```

## Evaluate a checkpoint

```bash
uv run cartpole-dqn evaluate \
  --model artifacts/checkpoint-<run-id>.pt \
  --episodes 10
```

With a window or video:

```bash
uv run cartpole-dqn evaluate --model MODEL.pt --episodes 3 --render
uv run cartpole-dqn evaluate --model MODEL.pt --episodes 3 --record-video --video-dir videos
```

The `play` alias is also available. Older, plain state-dict files such as `model_weights_*.pth` can still be loaded.

## Train remotely on CUDA

### Server requirements

- SSH key authentication is configured
- `uv` is in the `PATH`
- `nvidia-smi` works
- The NVIDIA driver supports the PyTorch CUDA version being used

For each run, the CLI creates an isolated remote working directory, synchronizes the current repository state, runs `uv sync --python 3.12 --frozen`, checks `nvidia-smi`, starts the same training CLI with `--device cuda`, and downloads the results. A different remote Python version can be selected with `--remote-python`.

```bash
export CARTPOLE_REMOTE_HOST=ml-user@gpu.example.org

uv run cartpole-dqn remote-train \
  --identity-file ~/.ssh/id_ed25519 \
  --steps 50000 \
  --no-mlflow \
  --local-output-dir artifacts/remote
```

For a specific CUDA wheel index:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --torch-index-url https://download.pytorch.org/whl/cu128 \
  --no-mlflow
```

Before the first real run, it is recommended to use:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --no-mlflow \
  --dry-run
```

By default, remote working directories are retained for troubleshooting. `--cleanup-remote` removes the isolated directory only after a successful transfer back. `--no-sync-back` disables the transfer back.

For remote runs, a central MLflow tracking URI reachable by both the client and server is the most robust option:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --mlflow-tracking-uri https://mlflow.example.org \
  --mlflow-experiment cartpole-cuda
```

Remote MLflow intentionally requires a shared tracking/artifact server; local remote stores are not copied back because of their non-portable absolute artifact URIs. Without a shared server, `--no-mlflow` must be set. Credentials belong in the protected server/remote environment, not in the tracking URI; sensitive URL components are redacted in CLI output.

### Remote configuration through the environment

- `CARTPOLE_REMOTE_HOST`
- `CARTPOLE_REMOTE_ROOT`
- `CARTPOLE_REMOTE_PORT`
- `CARTPOLE_REMOTE_IDENTITY_FILE`
- `CARTPOLE_TORCH_INDEX_URL`
- `CARTPOLE_REMOTE_PYTHON`

`--project-dir` selects the repository to synchronize and defaults to the current working directory. rsync respects its `.gitignore` and additionally excludes keys, `.env` files, local MLflow data, and model artifacts. Private keys and credentials are not written to the repository or MLflow parameters.

## Development

```bash
uv run pytest
uv run ruff check .
```

The core modules are located under `src/cartpole_dqn/`. Training knows nothing about the CLI, MLflow, or SSH; tracking provides MLflow and no-op adapters, and remote execution calls only the public CLI.
