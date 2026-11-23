#!/usr/bin/env bash
# Reuse the official installer in a selected existing Isaac Lab Conda env.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${STUDIO_ISAAC_PYTHON:-$HOME/miniconda3/envs/isaaclab/bin/python}"
ENV_PREFIX="$(dirname "$(dirname "$PYTHON")")"
ENV_NAME="$(basename "$ENV_PREFIX")"
CONDA="$(command -v conda || true)"
if [[ -z "$CONDA" && -x "$ENV_PREFIX/../../bin/conda" ]]; then
  CONDA="$(realpath "$ENV_PREFIX/../../bin/conda")"
fi
usage() {
  echo "Usage: scripts/environment/install.sh [--dry-run] [--smoke] [--repair]"
  echo "Uses the selected STUDIO_ISAAC_PYTHON and existing Isaac Lab / Isaac Sim."
  echo "Never upgrades NVIDIA drivers, CUDA, or system packages."
}
if [[ "${1:-}" == "--help" ]]; then usage; exit 0; fi
[[ -x "$PYTHON" ]] || { echo "Missing Isaac Lab Python: $PYTHON" >&2; exit 2; }
[[ -n "$CONDA" ]] || { echo "Conda executable not found for $PYTHON" >&2; exit 2; }
ARGS=()
case "${1:-}" in
  "") ;;
  --smoke) ARGS+=(--smoke) ;;
  --repair) ARGS+=(--skip-clone) ;;
  --dry-run)
    printf '%q run --no-capture-output -p %q bash %q\n' "$CONDA" "$ENV_PREFIX" "$ROOT/scripts/install.sh"
    exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
export ISAAC_CONDA_ENV="$ENV_NAME"
export LEGGED_GIT_BASE="${LEGGED_GIT_BASE:-https://github.com/JaimeBravoAlgaba}"
exec "$CONDA" run --no-capture-output -p "$ENV_PREFIX" bash "$ROOT/scripts/install.sh" "${ARGS[@]}"
