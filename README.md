# CartPole-v1 DQN

Ein reproduzierbares Deep-Q-Network für Gymnasium CartPole mit:

- CPU-/CUDA-Training mit korrektem Device-Handling
- MLflow-Tracking für Parameter, Metriken, Checkpoints und das PyTorch-Modell
- installierbarer CLI für Training und Evaluation
- SSH+rsync-Workflow für Training auf einem Remote-CUDA-Server

## Installation

Voraussetzungen: Python 3.12+, [uv](https://docs.astral.sh/uv/) und für Remote Runs zusätzlich `ssh` und `rsync`.

```bash
uv sync
uv run cartpole-dqn --help
```

## Lokal trainieren

```bash
uv run cartpole-dqn train \
  --steps 8192 \
  --device auto \
  --output-dir artifacts
```

`--device auto` verwendet CUDA, wenn die installierte PyTorch-Version und der Treiber CUDA bereitstellen, sonst CPU. `--device cuda` bricht bewusst ab, falls CUDA nicht verfügbar ist.

Der Befehl erzeugt unter `artifacts/`:

- `checkpoint-<run-id>.pt`: Gewichte plus Modell- und Trainingskonfiguration
- `summary-<run-id>.json`: Run-ID, Device und finale Metriken

Alle Hyperparameter sind über `cartpole-dqn train --help` steuerbar.

## MLflow

MLflow ist standardmäßig aktiv. Run-Metadaten liegen in `./mlflow.db`, Artefakte unter `./mlruns`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ein zentraler Tracking-Server kann per Option oder Umgebungsvariable gesetzt werden:

```bash
export MLFLOW_TRACKING_URI=https://mlflow.example.org
uv run cartpole-dqn train --mlflow-experiment cartpole-cuda --run-name baseline
```

Ohne Tracking:

```bash
uv run cartpole-dqn train --no-mlflow
```

## Checkpoint evaluieren

```bash
uv run cartpole-dqn evaluate \
  --model artifacts/checkpoint-<run-id>.pt \
  --episodes 10
```

Mit Fenster oder Video:

```bash
uv run cartpole-dqn evaluate --model MODEL.pt --episodes 3 --render
uv run cartpole-dqn evaluate --model MODEL.pt --episodes 3 --record-video --video-dir videos
```

Der Alias `play` ist ebenfalls verfügbar. Alte reine State-Dict-Dateien wie `model_weights_*.pth` werden weiterhin geladen.

## Remote auf CUDA trainieren

### Voraussetzungen auf dem Server

- SSH-Key-Authentifizierung ist eingerichtet
- `uv` ist im `PATH`
- `nvidia-smi` funktioniert
- der NVIDIA-Treiber unterstützt die verwendete PyTorch-CUDA-Version

Die CLI legt für jeden Run ein isoliertes Remote-Arbeitsverzeichnis an, synchronisiert den aktuellen Repository-Stand, führt `uv sync --python 3.12 --frozen` aus, prüft `nvidia-smi`, startet dieselbe Training-CLI mit `--device cuda` und lädt Ergebnisse zurück. Eine andere Remote-Python-Version kann mit `--remote-python` gewählt werden.

```bash
export CARTPOLE_REMOTE_HOST=ml-user@gpu.example.org

uv run cartpole-dqn remote-train \
  --identity-file ~/.ssh/id_ed25519 \
  --steps 50000 \
  --no-mlflow \
  --local-output-dir artifacts/remote
```

Für einen bestimmten CUDA-Wheel-Index:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --torch-index-url https://download.pytorch.org/whl/cu128 \
  --no-mlflow
```

Vor dem ersten echten Lauf empfiehlt sich:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --no-mlflow \
  --dry-run
```

Standardmäßig bleiben Remote-Arbeitsverzeichnisse zur Diagnose erhalten. `--cleanup-remote` entfernt das isolierte Verzeichnis erst nach erfolgreichem Rücktransfer. `--no-sync-back` deaktiviert den Rücktransfer.

Für Remote Runs ist ein von Client und Server erreichbarer zentraler MLflow-Tracking-URI die robusteste Variante:

```bash
uv run cartpole-dqn remote-train \
  --host ml-user@gpu.example.org \
  --mlflow-tracking-uri https://mlflow.example.org \
  --mlflow-experiment cartpole-cuda
```

Remote-MLflow erfordert bewusst einen gemeinsamen Tracking-/Artefakt-Server; lokale Remote-Stores werden wegen ihrer nicht portablen absoluten Artefakt-URIs nicht zurückkopiert. Ohne gemeinsamen Server muss `--no-mlflow` gesetzt werden. Zugangsdaten gehören in die geschützte Server-/Remote-Umgebung, nicht in die Tracking-URI; sensible URL-Bestandteile werden in der CLI-Ausgabe redigiert.

### Remote-Konfiguration per Umgebung

- `CARTPOLE_REMOTE_HOST`
- `CARTPOLE_REMOTE_ROOT`
- `CARTPOLE_REMOTE_PORT`
- `CARTPOLE_REMOTE_IDENTITY_FILE`
- `CARTPOLE_TORCH_INDEX_URL`
- `CARTPOLE_REMOTE_PYTHON`

`--project-dir` wählt das zu synchronisierende Repository und verwendet standardmäßig das aktuelle Arbeitsverzeichnis. rsync berücksichtigt dessen `.gitignore` und schließt zusätzlich Keys, `.env`-Dateien, lokale MLflow-Daten und Modellartefakte aus. Private Keys und Zugangsdaten werden nicht in das Repository oder MLflow-Parameter geschrieben.

## Entwicklung

```bash
uv run pytest
uv run ruff check .
```

Die Kernmodule liegen unter `src/cartpole_dqn/`. Training kennt weder CLI, MLflow noch SSH; Tracking besitzt MLflow- und No-op-Adapter, und Remote-Ausführung ruft ausschließlich die öffentliche CLI auf.
