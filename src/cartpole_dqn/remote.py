from __future__ import annotations

import os
import posixpath
import re
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

_HOST_PATTERN = re.compile(r"^(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9_.-]+$")
_REMOTE_PATH_PATTERN = re.compile(r"^/?[A-Za-z0-9_./-]+$")
_PYTHON_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+$")
_URL_PATTERN = re.compile(r"https?://[^\s'\"]+")


def _redact_urls(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        url = match.group(0)
        parsed = urlsplit(url)
        if parsed.username is None and not parsed.query:
            return url
        host = parsed.hostname or ""
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        netloc = f"***@{host}" if parsed.username is not None else host
        query = "REDACTED" if parsed.query else ""
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, ""))

    return _URL_PATTERN.sub(replace, value)


@dataclass(frozen=True, slots=True)
class RemoteExecutionConfig:
    host: str
    remote_root: str = ".cache/cartpole-dqn/runs"
    port: int = 22
    identity_file: Path | None = None
    local_output_dir: Path = Path("artifacts/remote")
    remote_python: str = "3.12"
    torch_index_url: str | None = None
    sync_back: bool = True
    cleanup_remote: bool = False

    def __post_init__(self) -> None:
        if not _HOST_PATTERN.fullmatch(self.host):
            raise ValueError(
                "host must look like 'hostname' or 'user@hostname' and contain no shell syntax"
            )
        if not _REMOTE_PATH_PATTERN.fullmatch(self.remote_root):
            raise ValueError(
                "remote_root may contain only letters, numbers, '_', '-', '.', and '/'"
            )
        if ".." in self.remote_root.split("/"):
            raise ValueError("remote_root must not contain '..'")
        if not 1 <= self.port <= 65_535:
            raise ValueError("port must be between 1 and 65535")
        if not _PYTHON_VERSION_PATTERN.fullmatch(self.remote_python):
            raise ValueError("remote_python must look like '3.12'")
        if self.identity_file is not None and not self.identity_file.expanduser().is_file():
            raise FileNotFoundError(f"SSH identity file not found: {self.identity_file}")


@dataclass(frozen=True, slots=True)
class PlannedCommand:
    stage: str
    argv: tuple[str, ...]

    def display(self) -> str:
        return _redact_urls(shlex.join(self.argv))


@dataclass(frozen=True, slots=True)
class RemoteRunResult:
    run_id: str
    remote_workspace: str
    local_run_dir: Path


class RemoteExecutor:
    """Plan and execute one SSH+rsync CUDA training run."""

    EXCLUDES = (
        ".git/",
        ".venv/",
        "__pycache__/",
        ".pytest_cache/",
        ".mypy_cache/",
        "artifacts/",
        "mlruns/",
        "mlflow.db",
        "videos/",
        ".env*",
        "*.pem",
        "*.key",
        "*.pth",
        "*.pt",
        "test.ipynb",
    )

    def __init__(
        self,
        project_dir: str | Path,
        config: RemoteExecutionConfig,
    ) -> None:
        self.project_dir = Path(project_dir).resolve()
        if not (self.project_dir / "pyproject.toml").is_file():
            raise ValueError(f"project directory has no pyproject.toml: {self.project_dir}")
        self.config = config

    def _ssh_base(self) -> list[str]:
        command = ["ssh", "-p", str(self.config.port)]
        if self.config.identity_file is not None:
            command.extend(
                ["-i", str(self.config.identity_file.expanduser().resolve())]
            )
        return command

    def _rsync_transport(self) -> str:
        return shlex.join(self._ssh_base())

    @staticmethod
    def new_run_id() -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return f"{timestamp}-{uuid4().hex[:8]}"

    def plan(
        self,
        train_arguments: Sequence[str],
        *,
        run_id: str | None = None,
    ) -> tuple[list[PlannedCommand], RemoteRunResult]:
        selected_run_id = run_id or self.new_run_id()
        workspace = posixpath.join(self.config.remote_root, selected_run_id)
        remote_source = posixpath.join(workspace, "source")
        local_run_dir = self.config.local_output_dir.expanduser() / selected_run_id

        mkdir_script = f"mkdir -p {shlex.quote(remote_source)} {shlex.quote(posixpath.join(workspace, 'output'))}"
        commands = [
            PlannedCommand(
                "prepare remote workspace",
                (*self._ssh_base(), self.config.host, mkdir_script),
            )
        ]

        rsync_command = [
            "rsync",
            "--archive",
            "--compress",
            "--delete",
            "--filter",
            ":- .gitignore",
            "-e",
            self._rsync_transport(),
        ]
        for pattern in self.EXCLUDES:
            rsync_command.extend(["--exclude", pattern])
        rsync_command.extend(
            [
                f"{self.project_dir}{os.sep}",
                f"{self.config.host}:{remote_source}/",
            ]
        )
        commands.append(PlannedCommand("synchronize source", tuple(rsync_command)))

        setup_commands = [
            "command -v uv >/dev/null",
            "nvidia-smi --query-gpu=name --format=csv,noheader",
            shlex.join(
                ["uv", "sync", "--python", self.config.remote_python, "--frozen"]
            ),
        ]
        if self.config.torch_index_url:
            install_command = [
                "uv",
                "pip",
                "install",
                "--python",
                ".venv/bin/python",
                "--index-url",
                self.config.torch_index_url,
                "--reinstall-package",
                "torch",
                "torch",
            ]
            setup_commands.append(shlex.join(install_command))

        remote_train = [
            "uv",
            "run",
            "--no-sync",
            "cartpole-dqn",
            "train",
            *train_arguments,
            "--device",
            "cuda",
            "--output-dir",
            "../output",
        ]
        training_script = "; ".join(
            [
                "set -euo pipefail",
                f"cd {shlex.quote(remote_source)}",
                *setup_commands,
                shlex.join(remote_train),
            ]
        )
        commands.append(
            PlannedCommand(
                "train on remote CUDA",
                (*self._ssh_base(), self.config.host, training_script),
            )
        )

        if self.config.sync_back:
            output_source = f"{self.config.host}:{posixpath.join(workspace, 'output')}/"
            commands.append(
                PlannedCommand(
                    "download checkpoints",
                    (
                        "rsync",
                        "--archive",
                        "--compress",
                        "-e",
                        self._rsync_transport(),
                        output_source,
                        f"{local_run_dir / 'output'}{os.sep}",
                    ),
                )
            )
        if self.config.cleanup_remote:
            cleanup_script = f"rm -rf -- {shlex.quote(workspace)}"
            commands.append(
                PlannedCommand(
                    "clean remote workspace",
                    (*self._ssh_base(), self.config.host, cleanup_script),
                )
            )

        return commands, RemoteRunResult(
            run_id=selected_run_id,
            remote_workspace=workspace,
            local_run_dir=local_run_dir,
        )

    def run(
        self,
        train_arguments: Sequence[str],
        *,
        dry_run: bool = False,
    ) -> RemoteRunResult:
        commands, result = self.plan(train_arguments)
        if self.config.sync_back and not dry_run:
            (result.local_run_dir / "output").mkdir(parents=True, exist_ok=True)

        for command in commands:
            print(f"[{command.stage}]\n$ {command.display()}", flush=True)
            if not dry_run:
                subprocess.run(command.argv, check=True)
        return result
