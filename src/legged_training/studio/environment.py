"""Read-only host diagnosis and explicit Python environment selection."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from legged_training.settings import ROOT


class EnvironmentService:
    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()
        self.workspace = self.root.parent
        self.state_dir = self.root / ".studio"
        self.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def config_path(self) -> Path:
        return self.state_dir / "settings.json"

    def settings(self) -> dict:
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (ValueError, OSError):
                pass
        return {}

    def save_interpreter(self, path: str) -> Path:
        p = Path(path).expanduser().resolve()
        if not p.is_file() or not os.access(p, os.X_OK) or p.name not in {"python", "python3", "python3.11"}:
            raise ValueError("Select an executable Python interpreter in your Isaac Lab Conda environment")
        self.config_path.write_text(json.dumps({"isaac_python": str(p)}, indent=2) + "\n")
        return p

    def isaac_python(self) -> Path | None:
        candidates = [
            self.settings().get("isaac_python"),
            os.environ.get("STUDIO_ISAAC_PYTHON"),
            self.workspace / "miniconda3/envs/isaaclab/bin/python",
            Path.home() / "miniconda3/envs/isaaclab/bin/python",
            Path.home() / "anaconda3/envs/isaaclab/bin/python",
            Path.home() / ".conda/envs/isaaclab/bin/python",
        ]
        for candidate in candidates:
            if not candidate:
                continue
            p = Path(candidate).expanduser().resolve()
            if p.is_file() and os.access(p, os.X_OK):
                return p
        return None

    def cpp_sources(self) -> Path:
        value = os.environ.get("LEGGED_SRC")
        return Path(value).expanduser().resolve() if value else self.workspace / "legged_ws/src"

    def diagnostic(self) -> dict:
        python = self.isaac_python()
        data = {
            "studio_python": sys.executable,
            "workspace": str(self.workspace),
            "isaac_python": str(python) if python else "",
            "cpp_source": str(self.cpp_sources()),
            "cpp_runtime": (self.cpp_sources() / "legged-runtime-cpp/CMakeLists.txt").is_file(),
            "git": shutil.which("git") is not None,
        }
        if python:
            code = (
                "import json,importlib.util,importlib.metadata as m,sys;"
                "names=['isaacsim','isaaclab','torch','rsl_rl','legged_runtime'];"
                "print(json.dumps({'python':sys.version.split()[0],"
                "'imports':{n:bool(importlib.util.find_spec(n)) for n in names}}))"
            )
            try:
                result = subprocess.run([str(python), "-c", code], text=True,
                                        capture_output=True, timeout=20)
                if result.returncode:
                    data["python_error"] = (result.stderr or result.stdout)[-1000:]
                else:
                    data.update(json.loads(result.stdout.strip().splitlines()[-1]))
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                data["python_error"] = str(exc)
        return data
