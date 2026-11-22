"""Write reproducible metadata; no Isaac Sim import needed."""
from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .contracts import observation_contract
from .settings import ROOT, load_yaml, write_json


def git_head(directory: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def initialize_run(cfg: dict, src: Path) -> Path:
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    stem = cfg["experiment"]["name"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = out / f"{stem}_{timestamp}"
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()
    write_json(folder / "experiment.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    write_json(folder / "observation_contract.json", observation_contract())
    snapshots = folder / "configs"
    snapshots.mkdir()
    for name, path in cfg["_paths"].items():
        (snapshots / (name + ".yaml")).write_bytes(Path(path).read_bytes())
    for project in ("legged-runtime-cpp", "legged-robot-description-cpp",
                    "legged-locomotion-cpp", "legged-joint-controller-cpp"):
        pass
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
        "utc": timestamp, "platform": platform.platform(),
        "python": platform.python_version(), "git": hashes, "packages": versions,
        "robot": cfg["robot"]["name"], "nominal_mode": cfg["controller"]["mode"],
    })
    return folder
