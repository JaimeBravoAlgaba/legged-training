"""Resolve semantic foot tip positions from physical bodies or URDF fixed frames.

Isaac importers may merge fixed terminal foot bodies into their calf parents.
This adapter only applies fixed URDF transforms; it does not duplicate IK.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


def foot_frame(urdf_path: str | Path, tip: str, actual_bodies: list[str]) -> tuple[int, tuple[float, float, float], str]:
    if tip in actual_bodies:
        return actual_bodies.index(tip), (0.0, 0.0, 0.0), tip
    root = ET.parse(urdf_path).getroot()
    for joint in root.findall("joint"):
        child = joint.find("child")
        if joint.attrib.get("type") == "fixed" and child is not None and child.get("link") == tip:
            parent = joint.find("parent")
            if parent is None or parent.get("link") not in actual_bodies:
                raise ValueError(f"Cannot resolve fixed foot {tip}: parent body missing in Isaac")
            origin = joint.find("origin")
            if origin is not None and origin.get("rpy", "0 0 0").strip() not in ("0 0 0", "0.0 0.0 0.0"):
                raise ValueError(f"Nonzero fixed-foot rotation requires a full transform: {tip}")
            offset = (0.0, 0.0, 0.0) if origin is None else tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            if len(offset) != 3:
                raise ValueError(f"Bad foot frame XYZ: {tip}")
            return actual_bodies.index(parent.get("link")), offset, parent.get("link")
    raise ValueError(f"Cannot find semantic tip {tip} or fixed-foot origin in {urdf_path}")


def foot_rigid_prim_paths(
    urdf_path: str | Path,
    foot_names: tuple[str, ...] | list[str],
    rigid_prim_paths: list[str],
) -> tuple[str, ...]:
    """Select a PhysX rigid body for each semantic foot, even in nested USD.

    The fixed terminal foot link may be welded into the calf body by the MJCF
    importer; in that case, map the contact sensor onto the calf rigid body.
    Keep the original semantic foot order, not the USD traversal order.
    """
    names = [path.rsplit("/", 1)[-1] for path in rigid_prim_paths]
    if len(names) != len(set(names)):
        raise ValueError("Ambiguous duplicate rigid-body names in MJCF-derived USD")
    selected = []
    for tip in foot_names:
        idx, _, _ = foot_frame(urdf_path, tip, names)
        selected.append(rigid_prim_paths[idx])
    if len(set(selected)) != len(selected):
        raise ValueError("Multiple semantic feet resolve to one rigid body")
    return tuple(selected)
