#!/usr/bin/env bash
# Explicit, controlled C++ pybind rebuild; does not modify OS/CUDA.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${LEGGED_SRC:-$ROOT/../legged_ws/src}"
PYTHON="${STUDIO_ISAAC_PYTHON:-$HOME/miniconda3/envs/isaaclab/bin/python}"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: scripts/environment/rebuild_runtime.sh [--dry-run]"
  echo "Variables: STUDIO_ISAAC_PYTHON, LEGGED_SRC"
  exit 0
fi
[[ -f "$SRC/legged-runtime-cpp/pyproject.toml" ]] || { echo "Missing C++ runtime source: $SRC" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Missing Isaac Lab Python: $PYTHON" >&2; exit 2; }
if [[ "${1:-}" == "--dry-run" ]]; then
  printf '%q -m pip install --no-deps -e %q\n' "$PYTHON" "$SRC/legged-runtime-cpp"
  exit 0
fi
[[ "${1:-}" == "" ]] || { echo "Unknown option" >&2; exit 2; }
exec "$PYTHON" -m pip install --no-deps -e "$SRC/legged-runtime-cpp"
