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
        documents: dict[str, str] | None = None,
        recipe_name: str | None = None,
    ) -> tuple[Path, dict]:
        changes = changes or {}
        if set(changes) - {"robot", "runtime", "scenario", "agent", "experiment"}:
            raise ConfigError("Unsupported override section")
        documents = documents or {}
        base = self.store.path("experiments", experiment, must_exist="experiment" not in documents)
        recipe_name = recipe_name or experiment
        self.store.path("experiments", recipe_name, must_exist=False)
        selected = {
            "robot": self.store.path("robots", robot, must_exist="robot" not in documents),
            "runtime": self.store.path("controllers", controller, must_exist="runtime" not in documents),
            "scenario": self.store.path("scenarios", scenario, must_exist="scenario" not in documents),
            "agent": self.store.path("agents", agent, must_exist="agent" not in documents),
        }
        documents = documents or {}
        if set(documents) - {"experiment", *selected}:
            raise ConfigError("Unknown draft document")
        sources = {key: documents[key] if key in documents else path.read_text(encoding="utf-8")
                   for key, path in {"experiment": base, **selected}.items()}
        sources = {key: ConfigStore.patch_text(text, changes.get(key, {})) if changes.get(key) else text
                   for key, text in sources.items()}
        parsed = {key: self.store.validate(text) for key, text in sources.items()}
        robot_name = parsed["robot"].get("name")
        scenario_name = parsed["scenario"].get("name")
        if not isinstance(robot_name, str) or not robot_name:
            raise ConfigError("Robot must declare its logical name")
        if not isinstance(scenario_name, str) or not scenario_name:
            raise ConfigError("Scenario must declare its logical name")
        mode = parsed["runtime"].get("locomotion", {}).get("control_mode")
        if mode not in {"static", "kinematic", "mpc"}:
            raise ConfigError("Controller must declare locomotion.control_mode")
        identifier = uuid.uuid4().hex[:12]
        path = self.root / "outputs" / "studio_specs" / f"studio_{identifier}"
        files = path / "configs"
        files.mkdir(parents=True, exist_ok=False)
        try:
            for key, source in selected.items():
                overridden = sources[key]
                self.store.validate(overridden)
                (files / f"{key}.yaml").write_text(overridden, encoding="utf-8")
            # Replace the experiment's selectors; do not mutate its original.
            selection = {
                "experiment.name": recipe_name,
                "robot.name": robot_name,
                "robot.config": str(files / "robot.yaml"),
                "controller.mode": mode,
                "controller.config": str(files / "runtime.yaml"),
                "scenario.name": scenario_name,
                "scenario.config": str(files / "scenario.yaml"),
                "agent.config": str(files / "agent.yaml"),
            }
            # Only replace schema sections after applying user experiment edits.
            edited = sources["experiment"]
            from ruamel.yaml import YAML
            import io
            yaml = YAML()
            yaml.preserve_quotes = True
            data = yaml.load(edited)
            # Scenario inline defaults from the template must not override a
            # completely different selected scenario configuration.
            data["scenario"] = {"name": scenario_name, "config": str(files / "scenario.yaml")}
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
                "id": identifier, "experiment": recipe_name, "robot": robot,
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
