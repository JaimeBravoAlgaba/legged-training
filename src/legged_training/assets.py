"""Create Isaac Lab USD from the physical MJCF while retaining the URDF for C++ IK.

The illustrative URDF is deliberately kinematics-only (zero inertial/collision
tags); importing it for physics would yield an invalid dynamics baseline.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET

from .settings import ROOT, robot_paths, source_root, SettingsError


def strip_world_geometries(source: Path, destination: Path) -> None:
    """Keep articulated body/dynamics; remove world ground and debug axes.

    The simulator creates its own single world ground plane. This source model
    has no relative external mesh assets; do not use for arbitrary MJCF projects.
    """
    tree = ET.parse(source)
    world = tree.getroot().find("worldbody")
    if world is None or not any(child.tag == "body" for child in world):
        raise SettingsError("MJCF must contain articulated robot body inside worldbody")
    for child in list(world):
        if child.tag in {"geom", "light", "camera"}:
            world.remove(child)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode", xml_declaration=True)


def prepare_asset(cfg: dict, src: Path | None = None, *, force: bool = False) -> Path:
    """Run after AppLauncher has started; returns converted USD file path."""
    src = src or source_root()
    robot_paths(cfg, src)  # Validate C++ kinematics inputs too.
    spec = cfg["_robot"]
    if spec.get("asset_format") != "mjcf":
        raise SettingsError("V1 requires a physically parameterized MJCF asset")
    original = (src / spec["simulation_repo"] / spec["mjcf"]).resolve()
    if not original.is_file():
        raise SettingsError(f"Missing physical MJCF: {original}")
    digest = hashlib.sha256(original.read_bytes()).hexdigest()[:12]
    cache = ROOT / "assets" / "cache" / cfg["robot"]["name"] / digest
    usd = cache / "robot.usd"
    if usd.is_file() and not force:
        return usd
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

    cache.mkdir(parents=True, exist_ok=True)
    reduced = cache / "robot_source.xml"
    strip_world_geometries(original, reduced)
    converter = MjcfConverter(MjcfConverterCfg(
        asset_path=str(reduced),
        usd_dir=str(cache),
        usd_file_name="robot.usd",
        fix_base=False,
        import_sites=True,
        import_inertia_tensor=True,
        force_usd_conversion=force,
    ))
    result = Path(converter.usd_path)
    if not result.is_file():
        raise RuntimeError(f"Isaac Lab MJCF conversion did not produce {result}")
    return result
