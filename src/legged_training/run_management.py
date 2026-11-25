"""Stable run identities, display names and exclusive checkpoint maintenance."""
from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .settings import ROOT

CHECKPOINT = re.compile(r"model_\d+\.pt")


def default_run_name(robot, when=None):
    when = when or datetime.now(timezone.utc)
    return f"{robot}_{when:%Y-%m-%d}"


def validate_run_name(value):
    name = str(value).strip()
    if not name or len(name) > 100 or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError("El nombre debe tener entre 1 y 100 caracteres, sin saltos de línea")
    return name


def checked_run(run, root=ROOT, *, simulation=False):
    path = Path(run)
    if path.is_symlink():
        raise ValueError("No se admiten enlaces simbólicos")
    path = path.resolve()
    outputs = (Path(root) / "outputs").resolve()
    allowed = {outputs, outputs / "simulations"} if simulation else {outputs}
    if path.parent not in allowed or not (path / "experiment.json").is_file():
        raise ValueError("Run no válido")
    return path


def run_name(run):
    run = Path(run)
    try:
        return validate_run_name(json.loads((run / "studio_name.json").read_text())["name"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        robot = json.loads((run / "experiment.json").read_text())["robot"]["name"]
        try:
            stamp = json.loads((run / "manifest.json").read_text())["utc"]
            when = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except (OSError, ValueError, KeyError, TypeError):
            match = re.search(r"\d{8}T\d{6}Z", run.name)
            when = datetime.strptime(match.group(), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc) if match else datetime.fromtimestamp((run / "experiment.json").stat().st_mtime, timezone.utc)
        return default_run_name(robot, when)
    except (OSError, ValueError, KeyError, TypeError):
        return run.name


def rename_run(run, name, root=ROOT):
    run = checked_run(run, root, simulation=True)
    name = validate_run_name(name)
    fd, filename = tempfile.mkstemp(prefix=".studio-name-", dir=run)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"name": name}, stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(filename, run / "studio_name.json")
    finally:
        if os.path.exists(filename):
            os.unlink(filename)
    return name


@contextmanager
def run_lock(run):
    """A process-held advisory lock shared by CLI, Studio and maintenance."""
    import fcntl
    path = Path(run) / ".run.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("La ejecución está en uso; detén entrenamiento/play/evaluación antes de continuar") from exc
        yield
    finally:
        os.close(fd)


def checkpoint_sizes(run):
    files = {}
    for path in Path(run).glob("model_*.pt"):
        if CHECKPOINT.fullmatch(path.name) and not path.is_symlink() and path.is_file():
            files[path.name] = path.stat().st_size
    return dict(sorted(files.items(), key=lambda item: int(item[0][6:-3]), reverse=True))


def delete_checkpoints(run, names, *, root=ROOT):
    run = checked_run(run, root)
    names = list(dict.fromkeys(names))
    if not names:
        raise ValueError("Selecciona al menos un checkpoint")
    with run_lock(run):
        available = checkpoint_sizes(run)
        if any(name not in available for name in names):
            raise ValueError("La selección contiene checkpoints inexistentes o no válidos")
        for name in names:
            (run / name).unlink()
        return sum(available[name] for name in names)


def delete_run(run, *, root=ROOT):
    """Remove only a validated training directory, never its source template."""
    import shutil
    run = checked_run(run, root)
    with run_lock(run):
        shutil.rmtree(run)
