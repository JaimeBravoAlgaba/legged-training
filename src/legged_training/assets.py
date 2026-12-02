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
    """After AppLauncher starts, convert the authoritative physical model to USD.

    Illustrative: physical MJCF; Soberano: canonical exported inertial/collision
    URDF (Xacro expansion remains supported for older snapshots). Neither path re-implements the C++ model.
    """
    src = src or source_root()
    paths = robot_paths(cfg, src)
    spec = cfg["_robot"]
    fmt = spec.get("asset_format")
    if fmt == "mjcf":
        original = (src / spec["simulation_repo"] / spec["mjcf"]).resolve()
    elif fmt == "urdf":
        original = paths["urdf"]
    else:
        raise SettingsError(f"Unsupported robot asset_format={fmt!r}; use mjcf or urdf")
    if not original.is_file():
        raise SettingsError(f"Missing physical {fmt.upper()} model: {original}")
    if fmt == "urdf":
        from .robot_sources import urdf_model_mass
        mass = urdf_model_mass(original)
        if cfg["controller"]["mode"] == "static":
            from .settings import load_yaml
            configured = float(load_yaml(cfg["_paths"]["runtime"])["locomotion"]["stance_controller"]["mass_kg"])
            if abs(mass - configured) > 0.02:
                raise SettingsError(
                    f"Static mass {configured} kg does not match physical URDF "
                    f"mass {mass:.4f} kg for {spec['name']}"
                )
    digest = hashlib.sha256()
    digest.update(original.read_bytes())
    digest.update(fmt.encode())
    digest.update(str(spec.get("visual_mode", "")).encode())
    # Distinguish new URDF converter settings from old MJCF cache.
    if fmt == "urdf":
        digest.update(b"urdf_converter_collision_proxy_v1_no_joint_drives")
    cache = ROOT / "assets" / "cache" / cfg["robot"]["name"] / digest.hexdigest()[:12]
    usd = cache / "robot.usd"
    if usd.is_file() and not force:
        return usd
    cache.mkdir(parents=True, exist_ok=True)
    if fmt == "mjcf":
        # The default headless Kit experience may not enable the importer.
        enable_mjcf_importer()
        from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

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
    else:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
        from .robot_sources import make_collision_proxy_urdf
        visual_mode = spec.get("visual_mode", "collision_proxy")
        if visual_mode != "collision_proxy":
            raise SettingsError(
                "URDF visual_mode currently supports collision_proxy only; "
                "mesh URI resolution must be configured for original DAE visuals"
            )
        staged_urdf = cache / "robot_source.urdf"
        make_collision_proxy_urdf(original, staged_urdf)
        converter = UrdfConverter(UrdfConverterCfg(
            asset_path=str(staged_urdf),
            usd_dir=str(cache),
            usd_file_name="robot.usd",
            fix_base=False,
            merge_fixed_joints=True,
            make_instanceable=False,
            collision_from_visuals=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                target_type="none",
                drive_type="force",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0, damping=0.0,
                ),
            ),
            force_usd_conversion=force,
        ))
    result = Path(converter.usd_path)
    if not result.is_file():
        raise RuntimeError(f"Isaac Lab {fmt.upper()} conversion did not produce {result}")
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
