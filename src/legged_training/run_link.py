"""Optional explicit link from an Isaac process to its Studio job."""
from __future__ import annotations
import json
import os
from pathlib import Path


def publish_run(run: Path, **metadata) -> None:
    marker = os.environ.get("LEGGED_STUDIO_RUN_FILE")
    if not marker:
        return
    path = Path(marker)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"run": str(run.resolve()), **metadata}), encoding="utf-8")
    os.replace(temporary, path)
