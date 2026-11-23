#!/usr/bin/env bash
# Installed Isaac Sim / Lab prerequisite; this wraps the existing official script.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: scripts/environment/install.sh [--dry-run] [--smoke]"
  echo "Requires an existing Isaac Sim 5.1 / Isaac Lab 2.3 Conda environment."
  echo "Does not change NVIDIA drivers, CUDA, or install system packages."
  exit 0
fi
if [[ "${1:-}" == "--dry-run" ]]; then
  echo "conda run -n isaaclab bash $ROOT/scripts/install.sh"
  exit 0
fi
case "${1:-}" in
  "") exec conda run --no-capture-output -n isaaclab bash "$ROOT/scripts/install.sh" ;;
  --smoke) exec conda run --no-capture-output -n isaaclab bash "$ROOT/scripts/install.sh" --smoke ;;
  *) echo "Unknown option" >&2; exit 2 ;;
esac
