"""Checkpoint discovery without importing Isaac Sim or PyTorch."""
from __future__ import annotations

from pathlib import Path


def select_checkpoint(run: Path, filename: str = "latest") -> Path:
    run = Path(run).expanduser().resolve()
    if filename != "latest":
        candidate = Path(filename).expanduser()
        if not candidate.is_file():
            candidate = run / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"No checkpoint: {candidate}")
        return candidate.resolve()
    candidates = sorted(run.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No model_*.pt in {run}; train first")
    return candidates[-1]
