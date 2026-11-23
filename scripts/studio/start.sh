#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: scripts/studio/start.sh [--dry-run]"
  echo "Default: local-only NiceGUI at http://127.0.0.1:8080"
  exit 0
fi
if [[ "${1:-}" == "--dry-run" ]]; then
  echo "$ROOT/.venv-studio/bin/legged-studio --host 127.0.0.1 --port 8080"
  exit 0
fi
[[ -x "$ROOT/.venv-studio/bin/legged-studio" ]] || {
  echo "Studio missing; run scripts/studio/bootstrap.sh" >&2; exit 2;
}
exec "$ROOT/.venv-studio/bin/legged-studio" --host 127.0.0.1 --port "${STUDIO_PORT:-8080}"
