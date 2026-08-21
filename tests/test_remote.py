from pathlib import Path

from cartpole_dqn.remote import PlannedCommand, RemoteExecutionConfig, RemoteExecutor


def test_remote_plan_syncs_trains_with_cuda_and_downloads(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='example'\n")
    config = RemoteExecutionConfig(
        host="ml@gpu.example.org",
        local_output_dir=tmp_path / "runs",
    )

    commands, result = RemoteExecutor(project, config).plan(
        ["--steps", "10", "--no-mlflow"],
        run_id="run-123",
    )

    assert result.remote_workspace.endswith("run-123")
    assert [command.stage for command in commands] == [
        "prepare remote workspace",
        "synchronize source",
        "train on remote CUDA",
        "download checkpoints",
    ]
    rsync = commands[1].argv
    assert "--exclude" in rsync
    assert ".venv/" in rsync
    assert "mlflow.db" in rsync
    assert ":- .gitignore" in rsync
    remote_script = commands[2].argv[-1]
    assert "nvidia-smi" in remote_script
    assert "uv sync --python 3.12 --frozen" in remote_script
    assert "uv run --no-sync cartpole-dqn" in remote_script
    assert "--device cuda" in remote_script
    assert "--no-mlflow" in remote_script


def test_display_redacts_credentials_from_urls() -> None:
    command = PlannedCommand(
        "secret",
        ("tool", "https://token:secret@example.org/simple?access_token=abc"),
    )

    display = command.display()

    assert "token" not in display
    assert "secret" not in display
    assert "access_token" not in display
    assert "https://***@example.org/simple?REDACTED" in display


def test_remote_config_rejects_shell_syntax() -> None:
    try:
        RemoteExecutionConfig(host="gpu.example.org; rm -rf /")
    except ValueError as error:
        assert "host" in str(error)
    else:
        raise AssertionError("unsafe host was accepted")
