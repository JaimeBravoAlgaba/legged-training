"""Offline ROS 2 timing profiles; no ROS, simulator or GUI imports."""
from __future__ import annotations

import csv
import json
import re
import shutil
import stat
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from .settings import ROOT

TOPIC = "/debug/timing"
MSGTYPE = "std_msgs/msg/Float64MultiArray"
FIELDS = (
    "stamp_s sequence spin_ms motor_poll_ms runtime_ms publish_ms "
    "cycle_ms period_ms previous_sleep_ms read_ms estimator_ms "
    "locomotion_ms controller_ms write_ms prepare_ms preview_ms "
    "mpc_solve_ms feet_ms ik_ms internal_poll_ms reply_span_ms "
    "bus_fr_ms bus_fl_ms bus_rr_ms bus_rl_ms "
    "fr_hip_ms fr_thigh_ms fr_calf_ms fl_hip_ms fl_thigh_ms fl_calf_ms "
    "rr_hip_ms rr_thigh_ms rr_calf_ms rl_hip_ms rl_thigh_ms rl_calf_ms "
    "replies mpc_attempted mpc_solved estimator_ran locomotion_ran controller_ran "
    "feedback_to_stage_ms stage_to_fr_ms stage_to_fl_ms stage_to_rr_ms stage_to_rl_ms "
    "cycle_start_monotonic_s read_start_ms estimator_start_ms locomotion_start_ms "
    "controller_start_ms write_start_ms estimator_updated locomotion_updated controller_updated "
    "estimator_input_age_ms locomotion_state_age_ms controller_state_age_ms "
    "controller_nominal_age_ms controller_residual_age_ms "
    "policy_ran policy_start_ms policy_compute_ms policy_observation_age_ms"
).split()
INDEX = {key: i for i, key in enumerate(FIELDS)}
STAGES = ("read", "estimator", "locomotion", "controller", "write", "policy")
GROUPS = {
    "Ciclo": "period_ms cycle_ms spin_ms publish_ms previous_sleep_ms runtime_ms",
    "Hardware": "motor_poll_ms internal_poll_ms reply_span_ms bus_fr_ms bus_fl_ms bus_rr_ms bus_rl_ms "
                "fr_hip_ms fr_thigh_ms fr_calf_ms fl_hip_ms fl_thigh_ms fl_calf_ms "
                "rr_hip_ms rr_thigh_ms rr_calf_ms rl_hip_ms rl_thigh_ms rl_calf_ms replies",
    "Ejecución": "read_ms estimator_ms locomotion_ms controller_ms write_ms "
                 "prepare_ms preview_ms mpc_solve_ms feet_ms ik_ms policy_compute_ms",
    "Inicios": "read_start_ms estimator_start_ms locomotion_start_ms controller_start_ms write_start_ms policy_start_ms",
    "Antigüedad": "estimator_input_age_ms locomotion_state_age_ms controller_state_age_ms "
                  "controller_nominal_age_ms controller_residual_age_ms policy_observation_age_ms",
    "Latencia host": "feedback_to_stage_ms stage_to_fr_ms stage_to_fl_ms stage_to_rr_ms stage_to_rl_ms",
    "Actualizaciones": "estimator_ran locomotion_ran controller_ran mpc_attempted mpc_solved "
                       "estimator_updated locomotion_updated controller_updated policy_ran",
    "Identificación": "stamp_s sequence cycle_start_monotonic_s",
}
GROUPS = {k: v.split() for k, v in GROUPS.items()}


def schema(message):
    dims = message.layout.dim
    if len(dims) != 1 or message.layout.data_offset != 0:
        raise ValueError("Invalid /debug/timing layout")
    names = [x.strip() for x in dims[0].label.split(",")]
    if len(names) not in (48, 66) or names != FIELDS[:len(names)] or len(message.data) != len(names):
        raise ValueError("Unknown /debug/timing schema; expected canonical 48 or 66 fields")
    if dims[0].size != len(names) or dims[0].stride != len(names):
        raise ValueError("Invalid /debug/timing dimension size or stride")
    return len(names)


@dataclass
class Recording:
    source: str
    width: int
    receipt_ns: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        if self.width not in (48, 66) or self.values.shape != (len(self.receipt_ns), len(FIELDS)):
            raise ValueError("Invalid timing sample matrix")
        if not len(self.receipt_ns) or np.any(np.diff(self.receipt_ns) < 0):
            raise ValueError("Empty recording or unordered bag timestamps")
        seq = self.column("sequence")
        if not np.all(np.isfinite(seq) & (seq >= 0) & (seq == np.floor(seq))):
            raise ValueError("Invalid timing sequence")
        if not np.any(np.isfinite(self.column("period_ms")) & (self.column("period_ms") > 0)):
            raise ValueError("No valid positive period samples")

    def column(self, key):
        return self.values[:, INDEX[key]]

    @property
    def time(self):
        return (self.receipt_ns - self.receipt_ns[0]) * 1e-9

    @property
    def host_time(self):
        # Prefer the source monotonic clock. Older recordings only have ROS stamp.
        return self.column("cycle_start_monotonic_s" if self.width == 66 else "stamp_s")

    def select(self, start=0., end=None):
        end = float(self.time[-1]) if end is None else float(end)
        if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end < start:
            raise ValueError("Invalid interval (seconds from first timing message)")
        mask = (self.time >= start) & (self.time <= end + 1e-12)
        if not np.any(mask):
            raise ValueError("No samples in selected interval")
        return Recording(self.source, self.width, self.receipt_ns[mask], self.values[mask])


def _validate_metadata(path):
    if path.is_dir():
        meta = path / "metadata.yaml"
        if not meta.is_file():
            raise ValueError("ROS 2 directory must contain metadata.yaml")
        info = yaml.safe_load(meta.read_text())["rosbag2_bagfile_information"]
        for name in info["relative_file_paths"]:
            member = (path / name).resolve()
            if not member.is_relative_to(path.resolve()) or not member.is_file():
                raise ValueError("Missing or unsafe rosbag member: " + name)
    elif path.suffix.lower() not in (".db3", ".mcap"):
        raise ValueError("Expected ROS 2 directory, .db3, .mcap or .zip")


@contextmanager
def bag_path(source):
    source = Path(source).expanduser().resolve(strict=True)
    if source.suffix.lower() != ".zip" or source.is_dir():
        _validate_metadata(source)
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="legged-timing-") as directory:
        root = Path(directory).resolve()
        with zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            if sum(x.file_size for x in members) > shutil.disk_usage(root).free:
                raise ValueError("Not enough disk space for rosbag ZIP")
            seen = set()
            for item in members:
                target = (root / item.filename).resolve()
                if (not target.is_relative_to(root) or stat.S_ISLNK(item.external_attr >> 16)
                        or target in seen):
                    raise ValueError("Unsafe or duplicate ZIP member")
                seen.add(target)
            archive.extractall(root)
        bags = [p.parent for p in root.rglob("metadata.yaml")]
        if not bags:
            bags = [p for p in root.rglob("*") if p.suffix.lower() in (".db3", ".mcap")]
        if len(bags) != 1:
            raise ValueError("ZIP must contain exactly one ROS 2 bag (include metadata for split bags)")
        _validate_metadata(bags[0])
        yield bags[0]


def read_bag(source, progress=None):
    try:
        from rosbags.rosbag2 import Reader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as exc:
        raise RuntimeError("Install legged-training[timing] or rerun Studio bootstrap") from exc
    store = get_typestore(Stores.ROS2_HUMBLE)
    chunks, stamps, block, times = [], [], [], []
    width = None
    with bag_path(source) as path, Reader(path) as reader:
        connections = [c for c in reader.connections if c.topic == TOPIC]
        if not connections:
            raise ValueError("Bag does not contain " + TOPIC)
        if any(c.msgtype != MSGTYPE for c in connections):
            raise ValueError("Unexpected message type on " + TOPIC)
        for connection, timestamp, raw in reader.messages(connections=connections):
            msg = store.deserialize_cdr(raw, connection.msgtype)
            current = schema(msg)
            if width is not None and current != width:
                raise ValueError("Timing schema changed within bag")
            width = current
            row = np.full(len(FIELDS), np.nan)
            row[:width] = msg.data
            block.append(row)
            times.append(timestamp)
            if len(block) == 4096:
                chunks.append(np.asarray(block))
                stamps.append(np.asarray(times, dtype=np.int64))
                block, times = [], []
                if progress:
                    progress(sum(len(c) for c in chunks))
    if block:
        chunks.append(np.asarray(block))
        stamps.append(np.asarray(times, dtype=np.int64))
    if not chunks:
        raise ValueError("No /debug/timing samples")
    result = Recording(str(Path(source).expanduser().resolve()), width,
                       np.concatenate(stamps), np.concatenate(chunks))
    if progress:
        progress(len(result.receipt_ns))
    return result


def stats(values):
    clean = np.asarray(values, dtype=float)
    finite = np.sort(clean[np.isfinite(clean)])
    result = {"n": int(len(finite)), "missing": int(len(clean)-len(finite))}
    keys = ("mean", "std", "p50", "p95", "p99", "min", "max")
    if len(finite):
        # Same nearest-rank convention as legged-ros2 report.
        numbers = (finite.mean(), finite.std(),
                   *(finite[max(0, int(np.ceil(q*len(finite)))-1)] for q in (.5,.95,.99)),
                   finite[0], finite[-1])
        result.update(zip(keys, map(float, numbers)))
    else:
        result.update(dict.fromkeys(keys))
    return result


def analyze(record, target_hz=None):
    if target_hz is not None and (not np.isfinite(target_hz) or target_hz <= 0):
        raise ValueError("Target frequency must be positive")
    seq_delta = np.diff(record.column("sequence"))
    host_delta = np.diff(record.host_time)
    valid = (seq_delta == 1) & np.isfinite(host_delta) & (host_delta > 0)
    period = record.column("period_ms")
    periods = period[np.isfinite(period) & (period > 0)]
    summary = {
        "samples": len(period), "duration_s": float(record.time[-1]),
        "frequency_hz": float(1000/periods.mean()),
        "period_mean_ms": float(periods.mean()), "jitter_std_ms": float(periods.std()),
        "period_p99_ms": stats(periods)["p99"],
        "received_rate_hz": float((len(period)-1)/record.time[-1]) if record.time[-1] > 0 else None,
        "missing_sequences": int(np.maximum(seq_delta-1, 0).sum()),
        "sequence_discontinuities": int(np.count_nonzero(seq_delta <= 0)),
        "invalid_source_intervals": int(np.count_nonzero((seq_delta == 1) & ~valid)),
        "target_hz": target_hz,
        "overrun_pct": float(100*np.mean(periods > 1000/target_hz)) if target_hz else None,
    }
    updates = {}
    for stage in ("estimator", "locomotion", "controller", "policy"):
        key = stage + "_updated" if record.width == 66 and stage != "policy" else stage + "_ran"
        ids = np.flatnonzero(record.column(key) == 1)
        intervals = np.diff(record.host_time[ids])
        # Do not bridge sequence resets, gaps, or invalid source-clock intervals.
        broken = np.r_[0, np.cumsum(~valid)]
        good = (broken[ids[1:]] == broken[ids[:-1]]) & (intervals > 0) & np.isfinite(intervals)
        intervals = intervals[good] * 1000
        updates[key] = {"count": int(len(ids)), "interval_ms": stats(intervals),
                        "frequency_hz": float(1000/intervals.mean()) if len(intervals) else None}
    chain = {}
    for bus in ("fr", "fl", "rr", "rl"):
        a, b = record.column("feedback_to_stage_ms")[:-1], record.column("stage_to_"+bus+"_ms")[1:]
        mask = (seq_delta == 1) & (np.diff(record.time) <= .1) & np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
        chain[bus] = stats((a+b)[mask])
    return {"summary": summary, "variables": {key: stats(record.column(key)) for key in FIELDS},
            "updates": updates, "host_chain_proxy_ms": chain}


def export_csv(record, path):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["bag_time_s", "receipt_ns", *FIELDS])
        for timestamp, row in zip(record.receipt_ns, record.values):
            writer.writerow([timestamp*1e-9, int(timestamp), *(float(x) if np.isfinite(x) else "" for x in row)])


class Profiles:
    def __init__(self, root=ROOT):
        self.root = Path(root) / "configs" / "timing"

    def path(self, key):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", key):
            raise ValueError("Profile ID must contain only letters, numbers, - or _")
        return self.root / (key + ".yaml")

    def list(self):
        return sorted(p.stem for p in self.root.glob("*.yaml"))

    def for_robot(self, robot):
        """IDs and display names of profiles explicitly associated with robot."""
        return {key: meta.get("name", key) for key in self.list()
                if (meta := self.metadata(key)).get("robot") == robot or
                (robot is None and not meta.get("robot"))}

    def assign(self, key, robot):
        meta = self.metadata(key)
        if meta.get("robot"):
            raise ValueError("Profile already belongs to a robot")
        self.rename(key, meta.get("name", key), robot)

    def save(self, key, record, *, start=0., end=None, robot=None, target_hz=None, name=None):
        path = self.path(key)
        if path.exists():
            raise ValueError("Profile already exists: " + key)
        selected = record.select(start, end)
        data = analyze(selected, target_hz)
        path.parent.mkdir(parents=True, exist_ok=True)
        sample = path.with_suffix(".npz")
        metadata = {"version": 1, "name": name or key, "robot": robot or None, "source": record.source,
                    "schema_fields": record.width, "interval_s": [float(start), float(record.time[-1] if end is None else end)],
                    "samples_file": sample.name, **data}
        temp = path.parent / (uuid4().hex + ".npz")
        try:
            np.savez_compressed(temp, receipt_ns=selected.receipt_ns, values=selected.values)
            with path.open("x", encoding="utf-8") as stream:
                try:
                    yaml.safe_dump(metadata, stream, sort_keys=False, allow_unicode=True)
                    temp.replace(sample)
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
        finally:
            temp.unlink(missing_ok=True)
        return metadata

    def metadata(self, key):
        return yaml.safe_load(self.path(key).read_text(encoding="utf-8"))

    def load(self, key):
        path = self.path(key)
        meta = self.metadata(key)
        sample = path.with_suffix(".npz")
        if meta["samples_file"] != sample.name or not sample.is_file():
            raise ValueError("Missing profile samples: " + str(sample))
        with np.load(sample, allow_pickle=False) as data:
            return meta, Recording(meta["source"], meta["schema_fields"], data["receipt_ns"], data["values"])

    def rename(self, key, name, robot=None):
        if not name.strip():
            raise ValueError("Profile name cannot be empty")
        path = self.path(key)
        meta = self.metadata(key)
        meta.update(name=name.strip(), robot=robot or None)
        temp = path.with_name(uuid4().hex + ".tmp")
        try:
            temp.write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def delete(self, key):
        path = self.path(key)
        path.unlink()
        path.with_suffix(".npz").unlink(missing_ok=True)


def add_cli(parser):
    commands = parser.add_subparsers(dest="timing_command", required=True)
    for name in ("inspect", "import"):
        cmd = commands.add_parser(name)
        cmd.add_argument("bag", type=Path)
        cmd.add_argument("--start", type=float, default=0.)
        cmd.add_argument("--end", type=float)
        cmd.add_argument("--target-hz", type=float)
        if name == "import":
            cmd.add_argument("--name", required=True)
            cmd.add_argument("--robot")
    commands.add_parser("list")
    for name in ("report", "export"):
        cmd = commands.add_parser(name)
        cmd.add_argument("name")
        if name == "export":
            cmd.add_argument("--output", type=Path, required=True)


def run_cli(args):
    profiles = Profiles()
    cmd = args.timing_command
    if cmd == "list":
        print("\n".join(profiles.list()))
    elif cmd in ("inspect", "import"):
        record = read_bag(args.bag)
        if cmd == "inspect":
            data = analyze(record.select(args.start, args.end), args.target_hz)
        else:
            data = profiles.save(args.name, record, start=args.start, end=args.end,
                                 robot=args.robot, target_hz=args.target_hz)
        print(json.dumps(data, indent=2, allow_nan=False))
    elif cmd == "report":
        print(json.dumps(profiles.metadata(args.name), indent=2, allow_nan=False))
    elif cmd == "export":
        _, record = profiles.load(args.name)
        export_csv(record, args.output)
    return 0
