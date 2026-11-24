"""Detached worker: the UI can close without stopping Isaac Lab.

Launched with the *Studio* interpreter; executes the chosen Isaac interpreter
as a child and writes durable logs and exit status.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    folder = Path(sys.argv[1]).resolve()
    spec = json.loads((folder / "spec.json").read_text())
    log = folder / "output.log"
    try:
        stats = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].strip().split()
        start_ticks = stats[19]
    except (OSError, ValueError, IndexError):
        start_ticks = None
    (folder / "worker.json").write_text(json.dumps({
        "pid": os.getpid(), "start_ticks": start_ticks,
    }))
    rc = 1
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write("$ " + " ".join(spec["argv"]) + "\n")
        stream.flush()
        try:
            env = dict(os.environ)
            env.update(spec["env"])
            env["LEGGED_STUDIO_RUN_FILE"] = str(folder / "run.json")
            rc = subprocess.call(
                spec["argv"], cwd=spec["cwd"], env=env,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            )
        except (OSError, ValueError) as exc:
            stream.write(f"Worker could not launch command: {exc}\n")
    (folder / "exit.json").write_text(json.dumps({
        "returncode": rc, "finished": datetime.now(timezone.utc).isoformat(),
    }) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
