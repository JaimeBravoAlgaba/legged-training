"""Configuration loading and source-tree resolution: safe without Isaac Sim."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
TOP_LEVEL = {"experiment", "robot", "controller", "policy", "simulation", "scenario", "observations", "rewards", "termination", "agent"}
SCENARIOS = {"flat_ground", "flat_ground_mixed"}


class SettingsError(ValueError):
    pass


def load_yaml(path: str | Path) -> dict:
    path = Path(path).expanduser()
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: expected YAML mapping")
    return data


def resolve_config(group: str, value: str, root: Path = ROOT) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    filename = candidate if candidate.suffix == ".yaml" else Path(f"{candidate}.yaml")
    path = root / "configs" / group / filename
    if not path.is_file():
        raise SettingsError(f"Missing {group} config: {path}")
    return path.resolve()


def load_experiment(name: str, root: Path = ROOT, *,
                    robot: str | None = None,
                    controller: str | None = None,
                    controller_config: str | None = None) -> dict:
    source = resolve_config("experiments", name, root)
    cfg = load_yaml(source)
    if robot is not None:
        cfg["robot"]["name"] = robot
    if controller is not None:
        cfg["controller"]["mode"] = controller
    if controller_config is not None:
        cfg["controller"]["config"] = controller_config
    elif robot is not None or controller is not None:
        # Robot-specific controller YAML must be selected before loading
        # a different physical robot. Never reuse 7.08 kg illustrate mass
        # for Soberano simply because the nominal mode is also "static".
        selected_robot = cfg["robot"]["name"]
        selected_mode = cfg["controller"]["mode"]
        specialized = root / "configs" / "controllers" / f"{selected_robot}_{selected_mode}.yaml"
        if specialized.is_file():
            cfg["controller"]["config"] = specialized.stem
        elif selected_robot == "illustrative":
            cfg["controller"]["config"] = selected_mode
        else:
            raise SettingsError(
                f"No validated controller YAML for robot={selected_robot!r}, "
                f"mode={selected_mode!r}. Supply --controller-config explicitly."
            )
    if robot is not None or controller is not None or controller_config is not None:
        cfg["experiment"]["name"] = (
            f"{cfg['experiment']['name']}_{cfg['robot']['name']}_{cfg['controller']['mode']}"
        )
    unknown = set(cfg) - TOP_LEVEL
    if unknown:
        raise SettingsError(f"Unknown experiment sections: {sorted(unknown)}")
    for section in ("experiment", "robot", "controller", "policy", "simulation", "scenario", "rewards", "termination", "agent"):
        if not isinstance(cfg.get(section), dict):
            raise SettingsError(f"Missing or invalid {section} section")
    if cfg["controller"].get("mode") not in {"kinematic", "static", "mpc"}:
        raise SettingsError("controller.mode must be kinematic, static or mpc")
    from .contracts import observation_fields, observation_version, policy_type, POSITION_POLICY, POSITION_VELOCITY_POLICY
    obs = cfg.get("observations", {})
    try:
        version = observation_version(cfg)
    except ValueError as exc:
        raise SettingsError(str(exc)) from exc
    try:
        expected_order = [name for name, _ in observation_fields(version, policy_type(cfg))]
    except ValueError as exc:
        raise SettingsError(str(exc)) from exc
    if obs.get("actor") != expected_order:
        raise SettingsError(f"Actor observation contract must match canonical order: {expected_order}")
    reward_keys = {"velocity_tracking", "yaw_tracking", "upright", "height_tracking", "residual_penalty", "residual_rate_penalty"}
    if version == 2:
        reward_keys |= {"torque_penalty", "termination_penalty", "sigmas"}
    if policy_type(cfg) == POSITION_VELOCITY_POLICY:
        reward_keys |= {"residual_velocity_penalty", "residual_velocity_rate_penalty"}
    if set(cfg["rewards"]) != reward_keys:
        raise SettingsError(f"Reward terms must be exactly {sorted(reward_keys)} in V{version}")
    if version == 2:
        rewards = cfg["rewards"]
        sigmas = rewards["sigmas"]
        positive = {"velocity_tracking", "yaw_tracking", "upright", "height_tracking"}
        if not isinstance(sigmas, dict) or set(sigmas) != positive:
            raise SettingsError("V2 requires four tracking sigmas")
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in sigmas.values()):
            raise SettingsError("Tracking sigmas must be finite and positive")
        for key in reward_keys - {"sigmas"}:
            val = float(rewards[key])
            if not math.isfinite(val) or (val < 0 if key in positive else val > 0):
                raise SettingsError(f"Invalid reward weight: {key}")
    if set(cfg["termination"]) != {"min_height_m", "max_tilt_rad"}:
        raise SettingsError("Unknown/missing termination limits")
    if float(cfg["termination"]["min_height_m"]) <= 0 or float(cfg["termination"]["max_tilt_rad"]) <= 0:
        raise SettingsError("Termination limits must be positive")
    if policy_type(cfg) not in (POSITION_POLICY, POSITION_VELOCITY_POLICY):
        raise SettingsError("Unsupported residual policy")
    if cfg["agent"].get("algorithm") != "ppo":
        raise SettingsError("Only PPO with RSL-RL is implemented")
    if cfg["scenario"].get("name") not in SCENARIOS:
        raise SettingsError("Unsupported flat-ground scenario")
    sim = cfg["simulation"]
    n, physics, policy = int(sim["num_envs"]), float(sim["physics_hz"]), float(cfg["policy"]["frequency_hz"])
    if n < 1 or physics <= 0 or policy <= 0 or abs(physics / policy - round(physics / policy)) > 1e-8:
        raise SettingsError("num_envs must be positive; physics_hz / policy.frequency_hz must be an integer")
    if not (math.isfinite(float(cfg["policy"]["action_scale_rad"])) and float(cfg["policy"]["action_scale_rad"]) > 0):
        raise SettingsError("action_scale_rad must be positive")
    if int(cfg["experiment"]["seed"]) < 0:
        raise SettingsError("seed must be nonnegative")
    # Scenario files are independent of the experiment. Inline keys override defaults.
    scenario_file = resolve_config("scenarios", cfg["scenario"].get("config", cfg["scenario"]["name"]), root)
    scenario = load_yaml(scenario_file)
    if scenario.get("name") != cfg["scenario"]["name"]:
        raise SettingsError("Scenario YAML name mismatch")
    scenario.update(cfg["scenario"])
    from .commands import mixture_weights
    try:
        mixture_weights(scenario)
    except (ValueError, TypeError, KeyError) as exc:
        raise SettingsError(str(exc)) from exc
    cfg["scenario"] = scenario
    robot_file = resolve_config("robots", cfg["robot"].get("config", cfg["robot"]["name"]), root)
    robot = load_yaml(robot_file)
    if robot.get("name") != cfg["robot"]["name"]:
        raise SettingsError("Experiment robot.name does not match selected robot YAML")
    native = load_yaml(resolve_config("controllers", cfg["controller"]["config"], root))
    if native.get("locomotion", {}).get("control_mode") != cfg["controller"]["mode"]:
        raise SettingsError("experiment controller.mode does not match native runtime locomotion.control_mode")
    if not native.get("safety", {}).get("allow_residual", False):
        raise SettingsError("native runtime safety.allow_residual must be true")
    if native.get("locomotion", {}).get("contact_feedback", True):
        raise SettingsError("V1 requires contact_feedback: false for nominal planner")
    scheduler = native.get("scheduler", {})
    if abs(float(scheduler.get("controller_hz", -1)) - physics) > 1e-8:
        raise SettingsError("runtime controller_hz must match simulation physics_hz")
    if abs(float(scheduler.get("residual_hz", -1)) - policy) > 1e-8:
        raise SettingsError("runtime residual_hz must match policy frequency_hz")
    if cfg["controller"]["mode"] == "static" and float(native["locomotion"]["stance_controller"]["mass_kg"]) <= 0:
        raise SettingsError("Static mode requires positive stance mass")
    max_q = float(native["safety"].get("residual_max_q", 0))
    if max_q <= 0 or float(cfg["policy"]["action_scale_rad"]) > max_q:
        raise SettingsError("action scale must be <= runtime residual_max_q and both positive")
    if policy_type(cfg) == POSITION_VELOCITY_POLICY:
        scale_dq = float(cfg["policy"].get("action_scale_rad_s", 0))
        max_dq = float(native["safety"].get("residual_max_dq", 0))
        if not (math.isfinite(scale_dq) and math.isfinite(max_dq) and 0 < scale_dq <= max_dq):
            raise SettingsError("velocity action scale must be positive and <= runtime residual_max_dq")
    cfg["_paths"] = {
        "experiment": str(source),
        "robot": str(robot_file),
        "runtime": str(resolve_config("controllers", cfg["controller"]["config"], root)),
        "agent": str(resolve_config("agents", cfg["agent"]["config"], root)),
        "scenario": str(scenario_file),
    }
    cfg["_robot"] = robot
    return cfg


def source_root(explicit: str | None = None) -> Path:
    candidates = [explicit, os.environ.get("LEGGED_SRC")]
    candidates.extend(str(root / "legged_ws" / "src") for root in (ROOT.parent, ROOT.parent.parent))
    candidates.extend(str(root / "src") for root in (ROOT.parent, ROOT.parent.parent))
    for candidate in candidates:
        if candidate:
            p = Path(candidate).expanduser().resolve()
            if (p / "legged-runtime-cpp").is_dir() and (p / "legged-robot-description-cpp").is_dir():
                return p
    raise SettingsError("Cannot find legged C++ sources. Set LEGGED_SRC=/path/to/legged_ws/src")


def robot_paths(cfg: dict, src: Path) -> dict[str, Path]:
    robot = cfg["_robot"]
    repo = src / robot["description_repo"]
    paths = {k: (repo / robot[k]).resolve() for k in ("urdf", "semantics")}
    if robot.get("xacro"):
        # The canonical Xacro wins over any old generated URDF checkout:
        # hashes ensure edits to source macros produce a fresh cached model.
        from .robot_sources import xacro_urdf

        paths["urdf"] = xacro_urdf(robot, src)
    for key, value in paths.items():
        if not value.is_file():
            raise SettingsError(f"Missing robot {key}: {value}")
    return paths


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
