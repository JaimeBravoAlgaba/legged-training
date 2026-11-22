"""Pure functions for deterministic joint-order and observation contracts."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# This ordering is frozen for export and physical inference (v1).
OBSERVATION_FIELDS = (
    ("base_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("command_velocity_b", 3),
    ("joint_position_offset", 12),
    ("joint_velocity", 12),
    ("contact_flags", 4),
    ("previous_residual_action", 12),
)
OBSERVATION_DIM = sum(size for _, size in OBSERVATION_FIELDS)
ACTION_DIM = 12


def canonical_joint_names(urdf_path: str | Path) -> tuple[str, ...]:
    """Match lexically sorted movable joint names of RobotModel."""
    root = ET.parse(urdf_path).getroot()
    found = [j.attrib["name"] for j in root.findall("joint")
             if j.attrib.get("type") in ("revolute", "continuous", "prismatic")]
    if len(found) != len(set(found)):
        raise ValueError("Duplicate movable joint name")
    return tuple(sorted(found))


def reorder_indices(actual: list[str] | tuple[str, ...], expected: list[str] | tuple[str, ...]) -> tuple[int, ...]:
    if len(actual) != len(set(actual)) or len(expected) != len(set(expected)):
        raise ValueError("Duplicated joint/body names")
    if set(expected) - set(actual):
        raise ValueError(f"Missing names: {sorted(set(expected) - set(actual))}")
    return tuple(actual.index(name) for name in expected)


def to_residual(actions, scale: float, max_q: float):
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != ACTION_DIM or not np.all(np.isfinite(a)):
        raise ValueError("Expected finite residual actions [N,12]")
    if not (0 < scale <= max_q):
        raise ValueError("Expected positive scale <= C++ residual limit")
    return np.clip(a, -1, 1) * scale


def observation_contract() -> dict:
    return {"version": 1, "fields": [{"name": n, "size": s} for n, s in OBSERVATION_FIELDS],
            "total_dim": OBSERVATION_DIM, "action_dim": ACTION_DIM,
            "action": {"name": "delta_q", "unit": "rad", "order": "canonical_joint_names"}}
