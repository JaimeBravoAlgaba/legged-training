"""Mark simulator cleanup for the Studio worker watchdog (no Isaac import)."""
import os
from pathlib import Path


def mark_shutdown():
    marker = os.environ.get("LEGGED_STUDIO_SHUTDOWN_FILE")
    if marker:
        try:
            Path(marker).touch()
        except OSError:
            pass
