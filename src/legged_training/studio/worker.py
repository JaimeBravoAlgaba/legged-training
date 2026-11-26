"""Detached worker: supervise the Isaac process group until it actually exits."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

INT_GRACE = 12.0
TERM_GRACE = 5.0
CLOSE_GRACE = 30.0


def _write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data) + "\n")
    temp.replace(path)


def group_alive(pgid):
    """Linux: ignore zombies, but keep waiting for live group members."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(stat[2]) == pgid and stat[0] != "Z":
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def send_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def main():
    folder = Path(sys.argv[1]).resolve()
    spec = json.loads((folder / "spec.json").read_text())
    log = folder / "output.log"
    requested = False
    def request_stop(_sig, _frame):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        stats = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].strip().split()
        start_ticks = stats[19]
    except (OSError, ValueError, IndexError):
        start_ticks = None
    _write_json(folder / "worker.json", {
        "pid": os.getpid(), "start_ticks": start_ticks, "supervision": 2,
    })
    rc = 1
    forced = False
    cancelled = False
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        commands = spec.get("commands", [spec["argv"]])
        labels = spec.get("labels", [""])
        batch = "commands" in spec
        completed = 0
        try:
            env = dict(os.environ)
            env.update(spec["env"])
            env["LEGGED_STUDIO_RUN_FILE"] = str(folder / "run.json")
            env["LEGGED_STUDIO_SHUTDOWN_FILE"] = str(folder / "shutdown")
            for index, argv in enumerate(commands):
                if requested or (folder / "stop_requested").exists():
                    cancelled = True
                    rc = -signal.SIGINT
                    break
                (folder / "shutdown").unlink(missing_ok=True)
                if batch:
                    _write_json(folder / "batch.json", {"total": len(commands), "completed": completed,
                        "labels": labels, "current": labels[index]})
                    stream.write(f"\n[Studio] Evaluación {index+1}/{len(commands)}: {labels[index]}\n")
                stream.write("$ " + " ".join(argv) + "\n")
                child = subprocess.Popen(argv, cwd=spec["cwd"], env=env,
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
                _write_json(folder / "child.json", {"pid": child.pid, "pgid": child.pid})
                deadline = None
                close_started = None
                stage = 0
                while True:
                    rc = child.poll()
                    now = time.monotonic()
                    stop = requested or (folder / "stop_requested").exists()
                    cancelled = cancelled or stop
                    if rc is not None and not group_alive(child.pid):
                        break
                    if close_started is None and ((folder / "shutdown").exists() or rc is not None):
                        close_started = now
                    hung = close_started is not None and now - close_started >= CLOSE_GRACE
                    if stage == 0 and (stop or hung):
                        stream.write("[Studio] Requesting Isaac shutdown (SIGINT).\n")
                        send_group(child.pid, signal.SIGINT)
                        stage, deadline = 1, now + INT_GRACE
                    elif stage == 1 and now >= deadline:
                        stream.write("[Studio] Isaac still active; sending SIGTERM.\n")
                        send_group(child.pid, signal.SIGTERM)
                        stage, deadline = 2, now + TERM_GRACE
                        forced = True
                    elif stage >= 2 and now >= deadline:
                        stream.write("[Studio] Isaac still active; sending SIGKILL.\n")
                        send_group(child.pid, signal.SIGKILL)
                        stage, deadline = 3, now + TERM_GRACE
                        forced = True
                    time.sleep(.25)
                if forced and not cancelled and rc == 0:
                    rc = 1
                stream.write(f"[Studio] Isaac process group exited (code {rc}).\n")
                if rc != 0 or cancelled:
                    break
                completed += 1
                if batch:
                    _write_json(folder / "batch.json", {"total": len(commands), "completed": completed,
                        "labels": labels})
        except (OSError, ValueError) as exc:
            rc = 1
            stream.write(f"Worker could not launch command: {exc}\n")
    _write_json(folder / "exit.json", {
        "returncode": rc, "cancelled": cancelled, "forced": forced,
        "finished": datetime.now(timezone.utc).isoformat(),
    })
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
