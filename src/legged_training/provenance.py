"""Write reproducible metadata; no Isaac Sim import needed."""
from __future__ import annotations

import importlib.metadata
import os
import re
from uuid import uuid4
from .run_management import rename_run, default_run_name, validate_run_name
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .contracts import contract_for
from .settings import ROOT, load_yaml, write_json


def git_head(directory: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def initialize_run(cfg: dict, src: Path, *, purpose="train") -> Path:
    out = ROOT / "outputs"
    if purpose in {"play", "smoke", "evaluate"}:
        out = out / "simulations"
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%dT%H%M%SZ")
    robot = str(cfg["robot"]["name"])
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", robot) or "robot"
    display = validate_run_name(os.environ.get("LEGGED_RUN_NAME") or default_run_name(robot, now))
    folder = out / f"{stem}_{timestamp}"
    try:
        folder.mkdir()
    except FileExistsError:
        folder = out / f"{stem}_{timestamp}_{uuid4().hex[:8]}"
        folder.mkdir()
    write_json(folder / "experiment.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    rename_run(folder, display, ROOT)
    write_json(folder / "observation_contract.json", contract_for(cfg))
    snapshots = folder / "configs"
    snapshots.mkdir()
    for name, path in cfg["_paths"].items():
        (snapshots / (name + ".yaml")).write_bytes(Path(path).read_bytes())
    hashes = {"legged-training": git_head(ROOT)}
    for project in ("legged-runtime-cpp", "legged-robot-description-cpp",
                    "legged-locomotion-cpp", "legged-joint-controller-cpp"):
        hashes[project] = git_head(src / project)
    versions = {}
    for name in ("isaaclab", "rsl-rl-lib", "torch", "numpy", "legged-training"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(folder / "manifest.json", {
        "utc": timestamp, "purpose": purpose, "experiment": cfg["experiment"]["name"], "platform": platform.platform(),
        "python": platform.python_version(), "git": hashes, "packages": versions,
        "robot": cfg["robot"]["name"], "nominal_mode": cfg["controller"]["mode"],
    })
    return folder
