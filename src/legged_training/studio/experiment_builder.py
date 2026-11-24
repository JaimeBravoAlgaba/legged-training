"""Build a fully isolated live experiment from selected YAMLs and UI overrides.

The C++/Isaac CLI remains the only simulation implementation. Every Studio
submission resolves and validates a frozen selection before launching jobs.
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from legged_training.settings import ROOT, SettingsError, load_experiment
from .config_store import ConfigStore, ConfigError


class ExperimentBuilder:
    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()
        self.store = ConfigStore(root)

    def create(
        self,
        *,
        experiment: str,
        robot: str,
        controller: str,
        scenario: str,
        agent: str,
        changes: dict[str, dict[str, Any]] | None = None,
        preview: bool = False,
    ) -> tuple[Path, dict]:
        changes = changes or {}
        if set(changes) - {"robot", "runtime", "scenario", "agent", "experiment"}:
            raise ConfigError("Unsupported override section")
        base = self.store.path("experiments", experiment)
        selected = {
            "robot": self.store.path("robots", robot),
            "runtime": self.store.path("controllers", controller),
            "scenario": self.store.path("scenarios", scenario),
            "agent": self.store.path("agents", agent),
        }
        from legged_training.settings import load_yaml
        robot_info = load_yaml(selected["robot"])
        scenario_info = load_yaml(selected["scenario"])
        if robot_info.get("name") != robot:
            raise ConfigError("Robot YAML name does not match the selection")
        if scenario_info.get("name") != scenario:
            raise ConfigError("Scenario YAML name does not match the selection")
        mode = load_yaml(selected["runtime"]).get("locomotion", {}).get("control_mode")
        if mode not in {"static", "kinematic", "mpc"}:
            raise ConfigError("Controller must declare locomotion.control_mode")
        identifier = uuid.uuid4().hex[:12]
        path = self.root / "outputs" / "studio_specs" / f"studio_{identifier}"
        files = path / "configs"
        files.mkdir(parents=True, exist_ok=False)
        try:
            for key, source in selected.items():
                original = source.read_text(encoding="utf-8")
                overridden = ConfigStore.patch_text(original, changes.get(key, {})) if changes.get(key) else original
                self.store.validate(overridden)
                (files / f"{key}.yaml").write_text(overridden, encoding="utf-8")
            original = base.read_text(encoding="utf-8")
            # Replace the experiment's selectors; do not mutate its original.
            selection = {
                "experiment.name": f"studio_{experiment}_{identifier}",
                "robot.name": robot,
                "robot.config": str(files / "robot.yaml"),
                "controller.mode": mode,
                "controller.config": str(files / "runtime.yaml"),
                "scenario.name": scenario,
                "scenario.config": str(files / "scenario.yaml"),
                "agent.config": str(files / "agent.yaml"),
            }
            # Only replace schema sections after applying user experiment edits.
            edited = ConfigStore.patch_text(original, changes.get("experiment", {}))
            from ruamel.yaml import YAML
            import io
            yaml = YAML()
            yaml.preserve_quotes = True
            data = yaml.load(edited)
            # Scenario inline defaults from the template must not override a
            # completely different selected scenario configuration.
            data["scenario"] = {"name": scenario, "config": str(files / "scenario.yaml")}
            for key, value in selection.items():
                ConfigStore.set_nested(data, key, value)
            buf = io.StringIO()
            yaml.dump(data, buf)
            experiment_path = files / "experiment.yaml"
            experiment_path.write_text(buf.getvalue(), encoding="utf-8")
            cfg = load_experiment(str(experiment_path), root=self.root)
            # A C++ run can only consume valid run YAML: rely on the same
            # loader used by the public CLI (scheduler, policy, gains, etc.).
            (path / "selection.json").write_text(json.dumps({
                "id": identifier, "experiment": experiment, "robot": robot,
                "controller": controller, "mode": mode, "scenario": scenario,
                "agent": agent, "overrides": changes,
                "experiment_path": str(experiment_path),
            }, indent=2, sort_keys=True), encoding="utf-8")
            if preview:
                shutil.rmtree(path)
            return experiment_path, cfg
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
