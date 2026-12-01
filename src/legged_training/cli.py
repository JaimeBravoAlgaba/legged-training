"""User-facing executable. Isaac Sim is started only for simulator commands."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from .settings import ROOT, SettingsError, load_experiment, robot_paths, source_root


def parser():
    p = argparse.ArgumentParser(prog="legged-train", description="Train/evaluate policies over legged C++ runtime")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list available experiments")
    sub.add_parser("doctor", help="validate local packages and C++ sources")
    studio = sub.add_parser("ui", help="Launch NiceGUI Studio (does not start Isaac Sim)")
    studio.add_argument("--host", default="127.0.0.1")
    studio.add_argument("--port", type=int, default=8080)
    from .timing import add_cli
    add_cli(sub.add_parser("timing", help="Offline ROS 2 timing analysis"))
    for name in ("assets", "smoke", "train", "finetune", "resume", "evaluate", "play", "export"):
        s = sub.add_parser(name)
        if name in ("assets", "smoke", "train", "finetune", "play", "evaluate"):
            s.add_argument("--experiment", default="static_residual_flat",
                           help="Experiment YAML name (live config when --run omitted)")
            s.add_argument("--robot", default=None, help="Robot YAML name, e.g. soberano")
            s.add_argument("--controller", choices=("kinematic", "static", "mpc"), default=None,
                           help="C++ nominal control mode; chooses robot-specific YAML if available")
            s.add_argument("--controller-config", default=None,
                           help="Native controller YAML name/path; must match --controller mode")
        if name == "assets":
            s.add_argument("--force", action="store_true")
        elif name in ("train", "smoke", "finetune"):
            s.add_argument("--num-envs", type=int)
            if name in ("train", "finetune"):
                s.add_argument("--max-iterations", type=int)
                if name == "finetune":
                    s.add_argument("--from-run", required=True, type=Path)
                    s.add_argument("--checkpoint", default="latest")
            else:
                s.add_argument("--steps", type=int, default=300)
        else:
            s.add_argument("--run", required=name not in ("play","evaluate"), type=Path,
                           help="Saved run snapshot (required for RL policy playback)")
            if name in ("evaluate", "play"):
                s.add_argument("--episodes", type=int, default=5)
                s.add_argument("--nominal-only", action="store_true")
                s.add_argument("--checkpoint", default="latest")
                if name == "play":
                    s.add_argument("--teleop", choices=("keyboard",), default=None,
                                   help="Interactive keyboard control of vx/vy/wz in Isaac Sim.")
                    s.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True,
                                   help="Pace manual simulation toward wall-clock time (default: on).")
            elif name == "resume":
                s.add_argument("--checkpoint", default="latest")
                s.add_argument("--max-iterations", type=int)
            else:
                s.add_argument("--checkpoint", default="latest")
                s.add_argument("--format", choices=["onnx"], default="onnx")
        if name != "export":
            s.add_argument("--legged-src", type=str, default=None)
        if name in ("train", "finetune", "resume", "evaluate", "play"):
            s.add_argument("--headless", action="store_true", help="override experiment UI and run without window")
    return p


def doctor():
    import importlib.metadata as meta
    failures = []
    for name in ("numpy", "PyYAML", "isaaclab", "rsl-rl-lib", "torch", "legged-training"):
        try:
            version = meta.version(name)
            print(f"OK  {name}: {version}")
        except meta.PackageNotFoundError:
            failures.append(name)
            print(f"NO  {name}: not installed")
    if importlib.util.find_spec("legged_runtime") is None:
        failures.append("legged_runtime")
        print("NO  legged_runtime: pybind11 module unavailable in this Python env")
    else:
        print("OK  legged_runtime: importable module found (runtime smoke test still required)")
    try:
        cfg = load_experiment("static_residual_flat")
        src = source_root()
        paths = robot_paths(cfg, src)
        sim_path = src / cfg["_robot"]["simulation_repo"] / cfg["_robot"]["mjcf"]
        if not sim_path.is_file():
            raise SettingsError(f"Missing physical simulation MJCF: {sim_path}")
        print(f"OK  C++ source root: {src}")
        if importlib.util.find_spec("legged_runtime") is not None:
            import legged_runtime
            control = legged_runtime.BatchControlPipeline(
                str(paths["urdf"]), str(paths["semantics"]), 1,
                runtime_config_path=cfg["_paths"]["runtime"])
            if control.num_envs != 1 or control.dof != 12:
                raise SettingsError("C++ pybind returned unexpected controller dimensions")
            print("OK  C++ Static controller: configured, one environment, 12 joints")
    except (SettingsError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"NO  local C++ sources or YAML: {exc}")
        failures.append("sources/config")
    try:
        version = meta.version("rsl-rl-lib")
        if int(version.split(".")[0]) != 3:
            failures.append("rsl-rl-lib incompatible version")
            print(f"NO  RSL-RL {version}: expected 3.x (3.0.1 API)")
    except (meta.PackageNotFoundError, ValueError):
        pass
    try:
        version = meta.version("isaaclab")
        if not version.startswith("2.3."):
            print(f"WARNING: Isaac Lab {version} not validated (expected 2.3.x)")
    except meta.PackageNotFoundError:
        pass
    if failures:
        print("Missing checks:", ", ".join(failures))
        return 1
    print("Offline checks passed. Run an Isaac Lab smoke test before training.")
    return 0


def _load_from_run(folder: Path) -> dict:
    from .settings import load_yaml
    folder = Path(folder).expanduser().resolve()
    path = folder / "experiment.json"
    if not path.is_file():
        raise SettingsError(f"Missing run snapshot: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_paths"] = {name: str(folder / "configs" / (name + ".yaml"))
                     for name in ("experiment", "robot", "runtime", "agent", "scenario")}
    for name, pathname in cfg["_paths"].items():
        if not Path(pathname).is_file():
            raise SettingsError(f"Missing immutable run config: {pathname}")
    cfg["_robot"] = load_yaml(cfg["_paths"]["robot"])
    if load_yaml(cfg["_paths"]["runtime"])["locomotion"]["control_mode"] != cfg["controller"]["mode"]:
        raise SettingsError("Run configuration/controller mode mismatch")
    return cfg


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "list":
        for path in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
            print(path.stem)
        return 0
    if args.command == "doctor":
        return doctor()
    if args.command == "ui":
        from legged_training.studio.main import main as studio_main
        return studio_main(["--host", args.host, "--port", str(args.port)])
    try:
        if args.command == "timing":
            from .timing import run_cli
            return run_cli(args)
        if args.command == "export":
            from .export import export_onnx
            from .run_management import run_lock
            with run_lock(Path(args.run).expanduser().resolve()):
                export_onnx(args.run, args.checkpoint)
            return 0
        creating = args.command in ("assets", "smoke", "train", "finetune") or (
            args.command in ("play","evaluate") and args.run is None
        )
        if creating:
            if args.command in ("play","evaluate") and not args.nominal_only:
                raise SettingsError(
                     "play/evaluate without --run requires --nominal-only. "
                    "RL playback needs a trained checkpoint and --run."
                )
            cfg = load_experiment(
                args.experiment, robot=args.robot, controller=args.controller,
                controller_config=args.controller_config,
            )
        else:
            if args.command in ("play","evaluate") and any(
                getattr(args, field) is not None
                for field in ("robot", "controller", "controller_config")
            ):
                raise SettingsError(
                    "Cannot override robot/controller of an immutable --run snapshot. "
                    "For nominal tuning, omit --run and pass --experiment/--robot/--controller."
                )
            cfg = _load_from_run(args.run)
        src = source_root(args.legged_src)
        robot_paths(cfg, src)
        if args.command in ("train", "smoke", "finetune"):
            if args.num_envs:
                cfg["simulation"]["num_envs"] = args.num_envs
            if args.command in ("train", "finetune") and args.max_iterations:
                cfg["agent"]["max_iterations"] = args.max_iterations
        from isaaclab.app import AppLauncher
        # AppLauncher honors LIVESTREAM=2 for private-network WebRTC and
        # automatically uses a headless Kit experience on the remote host.
        livestream = int(os.environ.get("LIVESTREAM", "0"))
        if args.command == "play" and args.teleop and livestream == 0 and (
            args.headless or os.environ.get("HEADLESS") == "1"
        ):
            raise SettingsError(
                "Keyboard teleop needs an Isaac Sim GUI or LIVESTREAM=2. "
                "For SSH: LIVESTREAM=2 ENABLE_CAMERAS=1 legged-train play ..."
            )
        launcher = AppLauncher({"headless": getattr(args, "headless", False) or (
            args.command != "play" and cfg["simulation"]["headless"])})
        app = launcher.app
        try:
            if os.environ.get("LEGGED_DEBUG_STARTUP") == "1":
                print("[legged-training][startup] Kit launched", flush=True)
            if args.command == "assets":
                from .assets import prepare_asset
                print(prepare_asset(cfg, src, force=args.force))
            else:
                from .runner import execute
                execute(args, cfg, src, app=app)
        except BaseException:
            # Kit shutdown can raise SystemExit(0), silently replacing an
            # earlier Python exception. Close Kit *inside* the handler,
            # suppress only shutdown failures, then re-raise the original.
            import traceback
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            from .shutdown import mark_shutdown
            mark_shutdown()
            try:
                if os.environ.get("LEGGED_DEBUG_STARTUP") == "1":
                    print("[legged-training][startup] closing Kit after error", flush=True)
                app.close()
            except BaseException as shutdown_error:
                print(f"[legged-training] Kit shutdown: {shutdown_error!r}", file=sys.stderr)
            raise
        else:
            from .shutdown import mark_shutdown
            mark_shutdown()
            if os.environ.get("LEGGED_DEBUG_STARTUP") == "1":
                print("[legged-training][startup] closing Kit", flush=True)
            app.close()
        return 0
    except (SettingsError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"legged-train: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
