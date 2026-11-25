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
JOINT_DIM = 12
ACTION_DIM = JOINT_DIM  # legacy snapshot contract, not live policy size
POSITION_POLICY = 'joint_position_residual'
POSITION_VELOCITY_POLICY = 'joint_position_velocity_residual'


def policy_type(cfg):
    return cfg.get('policy', {}).get('type', POSITION_POLICY)


def action_dim(cfg):
    return 2 * JOINT_DIM if policy_type(cfg) == POSITION_VELOCITY_POLICY else JOINT_DIM

OBSERVATION_FIELDS_V2 = (
    ("base_linear_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("base_height", 1),
    ("joint_position_offset", 12),
    ("joint_velocity", 12),
    ("measured_contacts", 4),
    ("command_velocity_b", 3),
    ("command_height", 1),
    ("command_orientation", 2),
    ("gait_phase_sin", 4),
    ("gait_phase_cos", 4),
    ("nominal_contacts", 4),
    ("previous_residual_action", 12),
)
LIMB_ORDER = ("front_left", "front_right", "rear_left", "rear_right")


def observation_fields(version: int = 1, kind: str = POSITION_POLICY):
    if kind not in (POSITION_POLICY, POSITION_VELOCITY_POLICY):
        raise ValueError(f"Unsupported policy type: {kind}")
    if kind == POSITION_VELOCITY_POLICY:
        if version != 2:
            raise ValueError("Joint position/velocity policy requires the gait observation contract")
        return OBSERVATION_FIELDS_V2[:-1] + (("previous_residual_action", 2*JOINT_DIM),)
    if version == 1:
        return OBSERVATION_FIELDS
    if version == 2:
        return OBSERVATION_FIELDS_V2
    raise ValueError(f"Unsupported observation contract V{version}")


def observation_version(cfg: dict) -> int:
    version = cfg.get("observations", {}).get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"Unsupported observation contract V{version}")
    return version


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


def observation_contract(version: int = 1, kind: str = POSITION_POLICY) -> dict:
    fields = observation_fields(version, kind)
    result = {"version": version, "fields": [{"name": n, "size": s} for n, s in fields],
              "total_dim": sum(s for _, s in fields), "action_dim": ACTION_DIM,
              "action": {"name": "delta_q", "unit": "rad", "order": "canonical_joint_names"}}
    if kind == POSITION_VELOCITY_POLICY:
        result["action_dim"] = 2*JOINT_DIM
        result["action"] = {"name":"delta_q_dq", "order":"canonical_joint_names",
                            "layout":[{"name":"delta_q","unit":"rad","start":0,"size":JOINT_DIM},
                                      {"name":"delta_dq","unit":"rad/s","start":JOINT_DIM,"size":JOINT_DIM}]}
        result["policy_type"] = kind
    if version == 2:
        units = ("m/s", "rad/s", "1", "m", "rad", "rad/s", "bool",
                 "m/s,m/s,rad/s", "m", "rad,rad", "1", "1", "bool", "1")
        for field, unit in zip(result["fields"], units):
            field["unit"] = unit
        result["limb_order"] = list(LIMB_ORDER)
        result["height_convention"] = "base root above local ground; target includes runtime ground_z_O"
        result["gait_timing"] = "latest completed nominal scheduler update; reset uses stance/zero phase until first tick"
    return result


def contract_for(cfg):
    return observation_contract(observation_version(cfg), policy_type(cfg))


def split_residual(actions, scale_q, scale_dq=0.):
    """Works with NumPy and Torch arrays; inputs are already clipped to [-1,1]."""
    if actions.ndim != 2 or actions.shape[1] not in (JOINT_DIM, 2*JOINT_DIM):
        raise ValueError("Expected [N,12] or [N,24] residual actions")
    q = actions[:, :JOINT_DIM] * scale_q
    dq = actions[:, JOINT_DIM:] * scale_dq if actions.shape[1] == 2*JOINT_DIM else None
    return q, dq
