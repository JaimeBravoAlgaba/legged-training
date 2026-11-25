"""Offline run discovery, TensorBoard scalar reading and bounded console access."""
from __future__ import annotations

import math
import re
from pathlib import Path

from legged_training.settings import ROOT


def existing_runs(root: Path = ROOT) -> dict[str, Path]:
    outputs = root / "outputs"
    if not outputs.is_dir():
        return {}
    return {p.name: p for p in sorted(outputs.iterdir(), reverse=True)
            if p.is_dir() and not p.is_symlink() and (p / "experiment.json").is_file()
            and not (p / "smoke.json").is_file()}


def training_runs(jobs):
    """Exclude known historical nominal/smoke sessions without hiding unknown old training runs."""
    runs = existing_runs(jobs.root)
    training, simulation = set(), set()
    for rec in jobs.list_all(limit=500):
        try:
            item = jobs.status(rec["id"])
            path = item.get("run")
            if not path:
                continue
            if item["kind"] in {"train", "finetune", "resume"}:
                training.add(path)
            elif item["kind"] in {"play", "smoke"} and "--run" not in __import__("json").loads(item["argv"]):
                simulation.add(path)
        except (OSError, ValueError, KeyError):
            continue
    return {name:path for name,path in runs.items() if str(path) not in simulation or str(path) in training or checkpoints(path)}


def checkpoints(run: Path) -> list[str]:
    from legged_training.run_management import checkpoint_sizes
    return list(checkpoint_sizes(run))


class ScalarReader:
    """Bounded reservoir per scalar; retain one accumulator per event file."""
    def __init__(self, run: Path, capacity: int = 5000, *, include_nonfinite: bool = False):
        self.run = run
        self.capacity = capacity
        self.include_nonfinite = include_nonfinite
        self.readers = {}
        self.errors = []

    def read(self) -> dict:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        result = {}
        self.errors = []
        for file in sorted(self.run.glob("events.out.tfevents*")):
            if not file.is_file() or file.is_symlink():
                continue
            try:
                if file not in self.readers:
                    self.readers[file] = EventAccumulator(str(file), size_guidance={"scalars": self.capacity})
                reader = self.readers[file]
                reader.Reload()
                for tag in reader.Tags().get("scalars", []):
                    by_step = result.setdefault(tag, {})
                    for item in reader.Scalars(tag):
                        if not self.include_nonfinite and not math.isfinite(item.value):
                            continue
                        point = (item.step, item.wall_time, item.value)
                        if item.step not in by_step or by_step[item.step][1] <= item.wall_time:
                            by_step[item.step] = point
            except Exception as exc:
                self.errors.append(f"{file.name}: {exc}")
        return {tag: sorted(points.values()) for tag, points in result.items()}


def export_metrics_csv(runs: dict[str, Path]) -> bytes:
    """All scalar tags and all stored points, independent of display reservoirs."""
    import csv
    import io
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["run", "metric", "iteration", "wall_time", "value"])
    for name, path in runs.items():
        reader = ScalarReader(path, capacity=0, include_nonfinite=True)
        series = reader.read()
        if reader.errors:
            raise OSError("Could not read full TensorBoard export: " + " · ".join(reader.errors))
        for tag, points in sorted(series.items()):
            for point in points:
                writer.writerow([name, tag, *point])
    return stream.getvalue().encode("utf-8")


def smooth(values: list[float], weight: float) -> list[float]:
    if not values:
        return []
    weight = min(0.99, max(0.0, weight))
    result = [values[0]]
    for value in values[1:]:
        result.append(weight * result[-1] + (1 - weight) * value)
    return result


class LogReader:
    """Read newly appended bytes; cap browser data and retain partial UTF-8."""
    def __init__(self, path: Path, window: int = 128_000):
        import codecs
        self.path = path
        self.window = window
        self.offset = 0
        self.text = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.reset()

    def reset(self, window: int | None = None):
        if window is not None:
            self.window = min(window, 2_000_000)
        self.offset = max(0, self.path.stat().st_size - self.window) if self.path.is_file() else 0
        self.text = ""
        self.decoder.reset()

    def read(self) -> str:
        if not self.path.is_file():
            return self.text
        size = self.path.stat().st_size
        if size < self.offset:
            self.reset()
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            chunk = stream.read(self.window)
            self.offset = stream.tell()
        self.text = (self.text + self.decoder.decode(chunk))[-self.window:]
        return self.text


def clean_console(text: str) -> str:
    # Strip ANSI escape sequences without interpreting arbitrary control codes.
    return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).replace("\r\n", "\n").replace("\r", "\n")


def hardware() -> dict:
    import psutil
    mem = psutil.virtual_memory()
    result = {"CPU %": psutil.cpu_percent(), "RAM GB": round(mem.used / 1e9, 2)}
    try:
        import pynvml as nv
        nv.nvmlInit()
        try:
            for index in range(nv.nvmlDeviceGetCount()):
                handle = nv.nvmlDeviceGetHandleByIndex(index)
                result[f"GPU {index} %"] = nv.nvmlDeviceGetUtilizationRates(handle).gpu
                result[f"VRAM {index} GB"] = round(nv.nvmlDeviceGetMemoryInfo(handle).used / 1e9, 2)
        finally:
            nv.nvmlShutdown()
    except Exception:
        pass
    return result
