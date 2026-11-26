#!/usr/bin/env bash
# Bootstrap Studio independently of Isaac Sim/Conda (no sudo).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: scripts/studio/bootstrap.sh [--dry-run]"
  echo "Create .venv-studio and install only the optional NiceGUI Studio dependencies."
  exit 0
fi
if [[ "${1:-}" == "--dry-run" ]]; then
  printf 'python3 -m venv %q\n' "$ROOT/.venv-studio"
  printf '%q -m pip install -e %q\n' "$ROOT/.venv-studio/bin/python" "$ROOT[studio]"
  exit 0
fi
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 2; }
python3 -m venv "$ROOT/.venv-studio"
"$ROOT/.venv-studio/bin/python" -m pip install -e "$ROOT[studio]"
"$ROOT/.venv-studio/bin/python" -m legged_training.studio.viewer_vendor
echo "Studio installed. Start with: $ROOT/scripts/studio/start.sh"
