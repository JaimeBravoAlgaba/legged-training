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
    # The minimal Isaac Lab headless Kit experience doesn't always load the
    # MJCF importer. Isaac Lab 2.3.x uses legacy Kit commands for conversion,
    # and they are only registered when this extension starts (Isaac Sim 5.1).
    enable_mjcf_importer()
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


def enable_mjcf_importer(manager=None) -> None:
    """Enable the Isaac Sim 5.1 importer before calling Isaac Lab's MjcfConverter.

    Called only after AppLauncher has started; avoid importing omni at module
    import time so offline tests/CLI can run without Isaac Sim.
    """
    extension_name = "isaacsim.asset.importer.mjcf"
    if manager is None:
        import omni.kit.app

        app = omni.kit.app.get_app()
        if app is None:
            raise RuntimeError("Kit must be started before enabling the MJCF importer")
        manager = app.get_extension_manager()
    if not manager.is_extension_enabled(extension_name):
        manager.set_extension_enabled_immediate(extension_name, True)
    if not manager.is_extension_enabled(extension_name):
        raise RuntimeError(
            f"Could not enable {extension_name}; check the Isaac Sim extension registry"
        )
