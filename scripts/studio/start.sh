#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
host=127.0.0.1
port="${STUDIO_PORT:-8080}"
dry_run=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      echo "Usage: scripts/studio/start.sh [--host HOST] [--port PORT] [--dry-run]"
      echo "Default: local-only NiceGUI at http://127.0.0.1:8080 (STUDIO_PORT can override the default port)"
      exit 0 ;;
    --host|--port)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      if [[ "$1" == "--host" ]]; then host="$2"; else port="$2"; fi
      shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [[ "$dry_run" == true ]]; then
  printf '%q --host %q --port %q\n' "$ROOT/.venv-studio/bin/legged-studio" "$host" "$port"
  exit 0
fi
[[ -x "$ROOT/.venv-studio/bin/legged-studio" ]] || {
  echo "Studio missing; run scripts/studio/bootstrap.sh" >&2; exit 2;
}
export PATH="$ROOT/.venv-studio/bin:$PATH"
if ! "$ROOT/.venv-studio/bin/python" -m legged_training.studio.viewer_vendor --check; then
  "$ROOT/.venv-studio/bin/python" -m legged_training.studio.viewer_vendor || echo "3D viewer dependencies missing; other Studio pages remain available." >&2
fi
exec "$ROOT/.venv-studio/bin/legged-studio" --host "$host" --port "$port"
