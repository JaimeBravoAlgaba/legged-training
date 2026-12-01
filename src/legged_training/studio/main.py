"""Start Legged Training Studio without importing Kit, Isaac Lab or Torch."""
from __future__ import annotations

import argparse


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="legged-studio")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address; default is localhost-only")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be in [1,65535]")
    try:
        from nicegui import ui
    except ImportError as exc:
        parser.error("NiceGUI is not installed; run: bash scripts/studio/bootstrap.sh")
    # Register @ui.page routes. No simulator import occurs here.
    from .ui import catalog, experiments, git, results, runs, simulation, system, timing  # noqa: F401
    from .robot_preview import register_routes
    register_routes()
    ui.run(host=args.host, port=args.port, show=False, reload=False, title="Legged Training Studio",
           favicon="🤖")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
