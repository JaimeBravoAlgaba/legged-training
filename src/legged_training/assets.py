"""Reproducible USD conversion using the installed Isaac Lab importer."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .settings import ROOT, robot_paths, source_root


def prepare_asset(cfg: dict, src: Path | None = None, *, force: bool = False) -> Path:
    """Must run *after* AppLauncher has initialized Isaac Sim."""
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    src = src or source_root()
    paths = robot_paths(cfg, src)
    original = paths["urdf"]
    digest = hashlib.sha256(original.read_bytes()).hexdigest()[:12]
    cache = ROOT / "assets" / "cache" / cfg["robot"]["name"] / digest
    usd = cache / "robot.usd"
    if usd.is_file() and not force:
        return usd
    cache.mkdir(parents=True, exist_ok=True)
    converter = UrdfConverter(UrdfConverterCfg(
        asset_path=str(original),
        usd_dir=str(cache),
        usd_file_name="robot.usd",
        fix_base=False,
        merge_fixed_joints=False,
    ))
    result = Path(converter.usd_path)
    if not result.is_file():
        raise RuntimeError(f"Isaac Lab URDF conversion did not produce {result}")
    return result
