#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: scripts/environment/verify.sh [--json]"
  exit 0
fi
[[ "${1:-}" == "" || "${1:-}" == "--json" ]] || { echo "Unknown option" >&2; exit 2; }
exec "$ROOT/.venv-studio/bin/python" -m legged_training.studio.cli environment
