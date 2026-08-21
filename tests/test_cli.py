from cartpole_dqn.cli import run


def test_remote_train_requires_shared_mlflow(capsys) -> None:
    exit_code = run(
        [
            "remote-train",
            "--host",
            "ml@gpu.example.org",
            "--dry-run",
        ]
    )

    error = capsys.readouterr().err
    assert exit_code == 2
    assert "shared server" in error


def test_remote_train_dry_run_prints_commands(capsys) -> None:
    exit_code = run(
        [
            "remote-train",
            "--host",
            "ml@gpu.example.org",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--warmup-steps",
            "1",
            "--no-mlflow",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "train on remote CUDA" in output
    assert "--device cuda" in output
    assert '"dry_run": true' in output
