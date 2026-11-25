"""Secure YAML catalog and round-trip parameter editing (no Isaac dependency)."""
from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

from legged_training.settings import ROOT

GROUPS = ("robots", "controllers", "scenarios", "agents", "experiments")
SAFE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,95}$")
# Informational: units, descriptions and widgets for common parameters.
FIELDS: dict[str, list[tuple[str, str, str, str]]] = {
    "robots": [
        ("base_height_m", "Altura inicial", "m", "number"),
        ("foot_radius_m", "Radio del pie", "m", "number"),
        ("effort_limit_nm", "Límite de par", "Nm", "number"),
    ],
    "controllers": [
        ("controller.kp", "Kp global", "Nm/rad", "number"),
        ("controller.kd", "Kd global", "Nm·s/rad", "number"),
        ("locomotion.base_height", "Altura nominal", "m", "number"),
        ("locomotion.period", "Periodo de marcha", "s", "number"),
        ("locomotion.duty", "Duty factor", "0–1", "number"),
        ("locomotion.swing_height", "Altura de swing", "m", "number"),
        ("locomotion.stance_controller.mass_kg", "Masa Static", "kg", "number"),
        ("locomotion.contact_feedback", "Feedback de contactos", "", "boolean"),
        ("locomotion.pause_when_idle", "Pausa en reposo", "", "boolean"),
    ],
    "scenarios": [
        ("friction", "Fricción", "", "number"),
        ("contact_force_threshold_n", "Umbral contacto", "N", "number"),
    ],
    "agents": [
        ("algorithm.learning_rate", "Learning rate", "", "number"),
        ("algorithm.gamma", "Descuento gamma", "", "number"),
    ],
    "experiments": [
        ("simulation.num_envs", "Entornos paralelos", "", "integer"),
        ("simulation.physics_hz", "Frecuencia física", "Hz", "number"),
        ("simulation.episode_length_s", "Duración episodio", "s", "number"),
        ("policy.frequency_hz", "Frecuencia política", "Hz", "number"),
        ("agent.max_iterations", "Iteraciones PPO", "", "integer"),
        ("scenario.contact_force_threshold_n", "Umbral contacto", "N", "number"),
    ],
}


class ConfigError(ValueError):
    pass


class ConfigStore:
    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()

    def folder(self, group: str) -> Path:
        if group not in GROUPS:
            raise ConfigError(f"Unsupported config group: {group!r}")
        return self.root / "configs" / group

    def names(self, group: str) -> list[str]:
        directory = self.folder(group)
        if not directory.is_dir():
            return []
        return sorted(p.stem for p in directory.glob("*.yaml")
                      if p.is_file() and not p.is_symlink() and SAFE_NAME.fullmatch(p.stem))

    def private_names(self, group: str) -> set[str]:
        """Recognize experiment-owned component aliases without altering YAML schema."""
        suffix={"robots":"robot","controllers":"runtime","scenarios":"scenario","agents":"agent"}.get(group)
        if not suffix:
            return set()
        available=set(self.names(group))
        return {f"{name}_{suffix}" for name in self.names("experiments")
                if f"{name}_{suffix}" in available}

    def component_references(self, group: str, name: str) -> set[str]:
        section={"robots":"robot","controllers":"controller","scenarios":"scenario","agents":"agent"}[group]
        refs=set()
        for experiment in self.names("experiments"):
            data=self.validate(self.read("experiments",experiment))
            selector=data.get(section,{})
            value=selector.get("config",selector.get("name",selector.get("mode","")))
            if Path(str(value)).stem==name:
                refs.add(experiment)
        return refs

    def remove_experiment(self, name: str):
        data=self.validate(self.read("experiments",name))
        owned=[]
        for group,section,suffix in (("robots","robot","robot"),("controllers","controller","runtime"),
                                     ("scenarios","scenario","scenario"),("agents","agent","agent")):
            alias=f"{name}_{suffix}"
            selector=data.get(section,{})
            if Path(str(selector.get("config",""))).stem==alias and alias in self.names(group):
                if self.component_references(group,alias)=={name}:
                    owned.append((group,alias))
        self.remove("experiments",name)
        for group,alias in owned:
            self.remove(group,alias)

    def shared_names(self, group: str) -> list[str]:
        return [name for name in self.names(group) if name not in self.private_names(group)]

    def path(self, group: str, name: str, *, must_exist: bool = True) -> Path:
        if not SAFE_NAME.fullmatch(str(name)):
            raise ConfigError("Configuration name must contain only letters, digits, '-' or '_'.")
        folder = self.folder(group).resolve()
        file = folder / f"{name}.yaml"
        # reject symlinks even if they happen to resolve inside the tree
        if file.is_symlink():
            raise ConfigError("Symlink configuration files are not allowed.")
        if not file.resolve().is_relative_to(folder):
            raise ConfigError("Configuration path escapes the allowed directory.")
        if must_exist and not file.is_file():
            raise ConfigError(f"Configuration does not exist: {group}/{name}")
        return file

    @staticmethod
    def validate(text: str) -> dict:
        try:
            result = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML: {exc}") from exc
        if not isinstance(result, dict):
            raise ConfigError("YAML document must be a mapping.")
        return result

    def read(self, group: str, name: str) -> str:
        return self.path(group, name).read_text(encoding="utf-8")

    def write(self, group: str, name: str, text: str, *, create: bool = False) -> Path:
        self.validate(text)
        path = self.path(group, name, must_exist=not create)
        if create and path.exists():
            raise ConfigError(f"Configuration already exists: {group}/{name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=f".{name}-", suffix=".yaml", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(text if text.endswith("\n") else text + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return path

    def duplicate(self, group: str, source: str, target: str) -> Path:
        return self.write(group, target, self.read(group, source), create=True)

    def remove(self, group: str, name: str) -> None:
        self.path(group, name).unlink()

    @staticmethod
    def get_nested(data: dict, dotted: str) -> Any:
        item: Any = data
        for part in dotted.split("."):
            if not isinstance(item, dict) or part not in item:
                return None
            item = item[part]
        return item

    @staticmethod
    def set_nested(data: dict, dotted: str, value: Any) -> None:
        item = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            if part not in item or item[part] is None:
                item[part] = {}
            if not isinstance(item[part], dict):
                raise ConfigError(f"Not a mapping: {part}")
            item = item[part]
        item[parts[-1]] = value

    @classmethod
    def patch_text(cls, text: str, values: dict[str, Any]) -> str:
        """Patch only named scalar fields; preserve comments with ruamel.yaml."""
        try:
            from ruamel.yaml import YAML
        except ImportError as exc:
            raise ConfigError("Install the Studio extra to edit structured YAML: pip install -e '.[studio]'") from exc
        loader = YAML()
        loader.preserve_quotes = True
        data = loader.load(text)
        if not isinstance(data, dict):
            raise ConfigError("Expected mapping")
        for dotted, value in values.items():
            cls.set_nested(data, dotted, value)
        result = io.StringIO()
        loader.dump(data, result)
        return result.getvalue()
