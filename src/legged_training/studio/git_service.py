"""Git operations restricted to explicitly configured source repositories."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config_store import ConfigError

REPOSITORIES = (
    "legged-training", "legged-runtime-cpp", "legged-locomotion-cpp",
    "legged-robot-description-cpp", "legged-platform-cpp",
    "legged-joint-controller-cpp", "legged-state-estimator-cpp",
    "legged-reference-generator-cpp", "leg-kinematics-cpp",
)


class GitService:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    def repo(self, name: str) -> Path:
        if name not in REPOSITORIES:
            raise ConfigError("Repository not on allowlist")
        base = self.workspace / ("legged-training" if name == "legged-training" else f"legged_ws/src/{name}")
        resolved = base.resolve()
        if not resolved.is_relative_to(self.workspace) or not (resolved / ".git").exists():
            raise ConfigError(f"Repository not installed: {name}")
        return resolved

    def _git(self, repo: str, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.repo(repo)), *args],
            text=True, capture_output=True, timeout=40, check=False,
        )
        if result.returncode:
            raise ConfigError(result.stderr.strip() or result.stdout.strip() or "Git command failed")
        return result.stdout

    def branch(self, repo: str) -> str:
        return self._git(repo, "branch", "--show-current").strip()

    def status(self, repo: str) -> list[dict]:
        raw = self._git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=normal")
        parts = raw.split("\0")
        items = []
        idx = 0
        while idx < len(parts) and parts[idx]:
            entry = parts[idx]
            code, path = entry[:2], entry[3:]
            if code[0] in "RC" or code[1] in "RC":
                idx += 1  # skip original path on rename/copy
            items.append({"code": code, "path": path})
            idx += 1
        return items

    def _safe_path(self, repo: str, path: str) -> str:
        if not path or path.startswith("-") or "\0" in path:
            raise ConfigError("Invalid git file selection")
        root = self.repo(repo)
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise ConfigError("Selected file outside the repository")
        # Git status is the source of allowable changes, no arbitrary staging.
        if path not in {item["path"] for item in self.status(repo)}:
            raise ConfigError("File is not in current Git status")
        return path

    def diff(self, repo: str, path: str) -> str:
        selected = self._safe_path(repo, path)
        unstaged = self._git(repo, "diff", "--", selected)
        staged = self._git(repo, "diff", "--cached", "--", selected)
        return (staged + "\n" + unstaged).strip() or "(No tracked diff; new file not yet staged)"

    def stage(self, repo: str, path: str) -> None:
        self._git(repo, "add", "--", self._safe_path(repo, path))

    def unstage(self, repo: str, path: str) -> None:
        self._git(repo, "restore", "--staged", "--", self._safe_path(repo, path))

    def commit(self, repo: str, message: str) -> str:
        msg = message.strip()
        if not 3 <= len(msg) <= 2000 or "\0" in msg:
            raise ConfigError("Commit message must be 3–2000 characters")
        if not self._git(repo, "diff", "--cached", "--name-only").strip():
            raise ConfigError("Stage at least one file before committing")
        self._git(repo, "commit", "-m", msg)
        return self._git(repo, "rev-parse", "--short", "HEAD").strip()

    def pull(self, repo: str) -> str:
        if self.status(repo):
            raise ConfigError("Commit or stash local changes before pulling")
        return self._git(repo, "pull", "--ff-only")

    def push(self, repo: str) -> str:
        return self._git(repo, "push")
