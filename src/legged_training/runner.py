"""Isaac Lab + RSL-RL execution. Imported only after AppLauncher has started."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from . import TASK_ID
from .assets import prepare_asset
from .contracts import OBSERVATION_DIM, ACTION_DIM, canonical_joint_names, contract_for, observation_version
from .envs.static_residual_env import StaticResidualEnvCfg
from .provenance import initialize_run
from .checkpoint import select_checkpoint
from .shutdown import mark_shutdown
from .settings import load_yaml, robot_paths, write_json
from .tasks import register_tasks


def make_environment(cfg: dict, src: Path, *, interactive: bool = False):
    register_tasks()
    paths = robot_paths(cfg, src)
    usd = prepare_asset(cfg, src)
    r = cfg["_robot"]
    env_cfg = StaticResidualEnvCfg()
    env_cfg.observation_version = observation_version(cfg)
    contract = contract_for(cfg)
    env_cfg.observation_space = contract["total_dim"]
    env_cfg.action_space = contract["action_dim"]
    env_cfg.ground_z_m = float(load_yaml(cfg["_paths"]["runtime"])["locomotion"].get("ground_z_O", 0.0))
    sim = cfg["simulation"]
    env_cfg.scene.num_envs = int(sim["num_envs"])
    env_cfg.sim.dt = 1.0 / float(sim["physics_hz"])
    env_cfg.sim.device = str(sim.get("device", "cuda:0"))
    env_cfg.decimation = int(round(float(sim["physics_hz"]) / float(cfg["policy"]["frequency_hz"])))
    env_cfg.sim.render_interval = env_cfg.decimation
    # Interactive sessions should not auto-reset every 15 seconds.
    # Safety terminations (fall/tilt/controller fault) still trigger resets.
    env_cfg.episode_length_s = 3600.0 if interactive else float(sim["episode_length_s"])
    if interactive:
        env_cfg.viewer.eye = (1.5, 1.3, 0.8)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
    env_cfg.seed = int(cfg["experiment"]["seed"])
    env_cfg.urdf_path = str(paths["urdf"])
    env_cfg.semantics_path = str(paths["semantics"])
    env_cfg.runtime_yaml = cfg["_paths"]["runtime"]
    env_cfg.experiment = {key: value for key, value in cfg.items() if not key.startswith("_")}
    env_cfg.foot_body_names = tuple(r["foot_body_names"])
    env_cfg.action_scale_rad = float(cfg["policy"]["action_scale_rad"])
    env_cfg.action_scale_rad_s = float(cfg["policy"].get("action_scale_rad_s", 0.0))
    env_cfg.base_height_m = float(r["base_height_m"])
    env_cfg.foot_radius_m = float(r["foot_radius_m"])
    env_cfg.effort_limit_nm = float(r["effort_limit_nm"])
    env_cfg.robot_cfg.spawn.usd_path = str(usd)
    # Isaac Sim 5.1 may mark /worldBody and the real base link as separate
    # articulation roots in MJCF-derived USD. Select the actual robot root,
    # relative to the USD prim_path, rather than searching ambiguously.
    root = r.get("articulation_root_prim_path")
    if root is not None:
        if not isinstance(root, str) or not root.startswith("/"):
            raise ValueError("robot.articulation_root_prim_path must be an absolute relative-USD path")
        env_cfg.robot_cfg.articulation_root_prim_path = root
    env_cfg.robot_cfg.init_state.pos = (0.0, 0.0, env_cfg.base_height_m)
    for part, angle in r["initial_joint_angles"].items():
        env_cfg.robot_cfg.init_state.joint_pos[f".*_{part}_joint"] = float(angle)
    env_cfg.robot_cfg.actuators["efforts"].effort_limit = env_cfg.effort_limit_nm
    return gym.make(TASK_ID, cfg=env_cfg)


def execute(args, cfg: dict, src: Path, *, app=None):
    if args.command in ("train", "smoke", "finetune") or (
        args.command in ("play","evaluate") and args.run is None
    ):
        # A new nominal GUI session snapshots the current experiment/YAML
        # exactly like training; existing RL runs remain immutable.
        run = initialize_run(cfg, src, purpose=args.command)
    else:
        run = Path(args.run).resolve()
    from contextlib import ExitStack
    from .run_management import run_lock
    with ExitStack() as locks:
        if args.command == "finetune":
            locks.enter_context(run_lock(Path(args.from_run).resolve()))
        locks.enter_context(run_lock(run))
        return _execute_run(args, cfg, src, run, app=app)


def _execute_run(args, cfg, src, run, *, app=None):
    from .run_link import publish_run
    publish_run(run, command=args.command)
    if args.command == "play":
        cfg["simulation"]["num_envs"] = 1
    if os.environ.get("LEGGED_DEBUG_STARTUP") == "1":
        print("[legged-training][startup] constructing Gym environment", flush=True)
    env = make_environment(cfg, src, interactive=args.command == "play" and bool(getattr(args, "teleop", None)))
    if os.environ.get("LEGGED_DEBUG_STARTUP") == "1":
        print("[legged-training][startup] Gym environment initialized", flush=True)
    if args.command == "smoke":
        finished = 0
        failures = 0
        end_counts = [0, 0, 0, 0]
        totals = []
        try:
            env.reset()
            for i in range(args.steps):
                actions = torch.zeros((env.unwrapped.num_envs, env.unwrapped.cfg.action_space), device=env.unwrapped.device)
                _, reward, terminated, truncated, _ = env.step(actions)
                if not torch.all(torch.isfinite(reward)):
                    raise RuntimeError(f"Non-finite reward at smoke step {i}")
                counts = env.unwrapped._last_end.sum(dim=0).tolist()
                for index, count in enumerate(counts):
                    end_counts[index] += int(count)
                failures += int(counts[2])
                finished += int((terminated | truncated).sum().item())
                totals.append(float(reward.mean().item()))
            result = {"steps": args.steps, "num_envs": env.unwrapped.num_envs,
                      "episodes_completed": finished, "invalid_controller_steps": failures,
                      "termination_counts": dict(zip(("low_height", "tilt", "controller_failure", "timeout"), end_counts)),
                      "episodes_completed_normally": end_counts[3],
                      "mean_reward": sum(totals) / max(len(totals), 1)}
            write_json(run / "smoke.json", result)
            publish_run(run, command=args.command, result_file="smoke.json")
            print(json.dumps(result, indent=2))
            if failures:
                raise RuntimeError(f"C++ controller produced invalid commands in smoke test: {failures}")
        finally:
            mark_shutdown()
            env.close()
        return
    env.unwrapped._studio_metrics_enabled = args.command in ("train", "resume", "finetune") or (
        args.command == "evaluate" and observation_version(cfg) == 2)
    wrapped = RslRlVecEnvWrapper(env)
    train_cfg = load_yaml(cfg["_paths"]["agent"])
    train_cfg["seed"] = int(cfg["experiment"]["seed"])
    if args.command in ("train", "resume", "finetune"):
        train_cfg["logger"] = "tensorboard"
    # RSL-RL 4 changed the observation-group contract; the v1 project pins 2/3.
    import importlib.metadata
    version = importlib.metadata.version("rsl-rl-lib")
    if int(version.split(".")[0]) != 3:
        raise RuntimeError(f"RSL-RL 3.x is required by this integration (found {version}); do not silently use another API")
    torch.manual_seed(train_cfg["seed"])
    torch.cuda.manual_seed_all(train_cfg["seed"])
    device = str(cfg["simulation"].get("device", "cuda:0"))
    baseline = args.command in ("evaluate", "play") and bool(args.nominal_only)
    runner = None if baseline else OnPolicyRunner(wrapped, train_cfg, log_dir=str(run), device=device)
    checkpoint = None
    try:
        if args.command == "train" and observation_version(cfg) == 2:
            last = [m for m in runner.alg.policy.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)
        if args.command in ("resume", "evaluate", "play") and not baseline:
            checkpoint = select_checkpoint(run, args.checkpoint)
            runner.load(str(checkpoint))
            print(f"Loaded checkpoint: {checkpoint}")
        if args.command == "finetune":
            source_cfg = json.loads((Path(args.from_run) / "experiment.json").read_text())
            if contract_for(source_cfg) != contract_for(cfg):
                raise ValueError("Cannot fine-tune across different observation/action contracts")
            original = select_checkpoint(args.from_run, args.checkpoint)
            runner.load(str(original), load_optimizer=False)
            # RSL-RL load() restores the checkpoint iteration even when it skips
            # the optimizer. Fine-tuning is a new run, so start at iteration zero.
            runner.current_learning_iteration = 0
            write_json(run / "finetune_source.json", {"source_checkpoint": str(original),
                "optimizer_restored": False, "new_run_iteration_zero": True})
            print(f"Initializing new run from policy weights: {original}")
        if args.command in ("train", "resume", "finetune"):
            iterations = args.max_iterations or cfg["agent"]["max_iterations"]
            if args.command == "resume" and iterations <= 0:
                raise ValueError("resume requires a positive iteration count")
            publish_run(run, command=args.command, start_iteration=int(runner.current_learning_iteration),
                        iterations=int(iterations), transitions_per_iteration=int(train_cfg["num_steps_per_env"]) * int(wrapped.num_envs))
            runner.learn(num_learning_iterations=int(iterations), init_at_random_ep_len=observation_version(cfg) == 1)
            print(f"Run output: {run}")
        elif args.command == "play" and args.teleop == "keyboard":
            if app is None:
                raise RuntimeError("Keyboard teleop requires a running Isaac Sim application")
            from .teleop import run_keyboard_teleop
            policy = None if baseline else runner.get_inference_policy(device=wrapped.device)
            run_keyboard_teleop(
                wrapped, policy=policy, nominal_only=baseline,
                app=app, realtime=args.realtime,
            )
        else:
            nominal = bool(args.nominal_only)
            if nominal and args.command == "evaluate":
                # Evaluation can compare Static baseline with a saved policy.
                pass
            policy = None if baseline else runner.get_inference_policy(device=wrapped.device)
            if args.command == "evaluate":
                # Re-seed after policy construction; different terminations can
                # still change subsequent command draws.
                torch.manual_seed(train_cfg["seed"])
                torch.cuda.manual_seed_all(train_cfg["seed"])
            initial = wrapped.get_observations()
            observations = initial[0] if isinstance(initial, tuple) else initial
            finished = 0
            reward_sum = 0.0
            steps = 0
            fallen = 0
            end_counts = [0, 0, 0, 0]
            from isaaclab.utils.math import quat_apply_inverse
            sums = {"vx_abs_error": 0.0, "vy_abs_error": 0.0, "wz_abs_error": 0.0,
                    "tilt_rms_rad": 0.0, "height_abs_error_m": 0.0,
                    "cpp_batch_ms": 0.0, "gpu_to_cpu_ms": 0.0, "cpu_to_gpu_ms": 0.0}
            torque_sq_sum = 0.0
            max_steps = max(100, int(args.episodes * float(cfg["simulation"]["episode_length_s"]) /
                                     (env.unwrapped.step_dt) * 3))
            with torch.inference_mode():
                while finished < args.episodes and steps < max_steps:
                    actions = torch.zeros((wrapped.num_envs, env.unwrapped.cfg.action_space), device=wrapped.device) if nominal else policy(observations)
                    observations, rewards, dones, infos = wrapped.step(actions)
                    reward_sum += float(rewards.float().mean().item())
                    steps += 1
                    u = env.unwrapped
                    if u.cfg.observation_version == 2 and hasattr(u, "_last_step_metrics"):
                        log = u._last_step_metrics
                        for axis in ("vx", "vy"):
                            sums[axis + "_abs_error"] += float(log["Locomotion/" + axis + "_abs_error_mps"].item())
                        sums["wz_abs_error"] += float(log["Locomotion/wz_abs_error_radps"].item())
                        sums["height_abs_error_m"] += float(log["Locomotion/height_abs_error_m"].item())
                        sums["tilt_rms_rad"] += float(log["Locomotion/mean_step_tilt_rms_rad"].square().item())
                    else:
                        d = u.robot.data
                        lin_b = quat_apply_inverse(d.root_quat_w, d.root_lin_vel_w)
                        ang_b = quat_apply_inverse(d.root_quat_w, d.root_ang_vel_w)
                        sums["vx_abs_error"] += float(torch.abs(lin_b[:, 0] - u._commands[:, 0]).mean().item())
                        sums["vy_abs_error"] += float(torch.abs(lin_b[:, 1] - u._commands[:, 1]).mean().item())
                        sums["wz_abs_error"] += float(torch.abs(ang_b[:, 2] - u._commands[:, 2]).mean().item())
                        tilt = torch.acos(torch.clamp(-d.projected_gravity_b[:, 2], -1., 1.))
                        sums["tilt_rms_rad"] += float(torch.square(tilt).mean().item())
                        target_height = u.cfg.base_height_m if u.cfg.observation_version == 1 else u.cfg.base_height_m - u.cfg.foot_radius_m + u.cfg.ground_z_m
                        height_err = torch.abs(d.root_pos_w[:, 2] - u.scene.env_origins[:, 2] - target_height)
                        sums["height_abs_error_m"] += float(height_err.mean().item())
                    if u.cfg.observation_version == 2 and hasattr(u, "_last_step_metrics"):
                        torque_sq_sum += float(u._last_step_metrics["Effort/target_rms_Nm"].square().item())
                    else:
                        torque_sq_sum += float(u.adapter.last_torque.square().mean().item())
                    timing = u.adapter.last_timing
                    for key in ("cpp_batch", "gpu_to_cpu", "cpu_to_gpu"):
                        sums[key + "_ms"] += float(timing.get(key + "_s", 0.)) * 1e3
                    for index, count in enumerate(u._last_end.sum(dim=0).tolist()):
                        end_counts[index] += int(count)
                    term = u.reset_terminated
                    fallen += int(term.sum().item())
                    finished += int(dones.sum().item())
                    if steps % 100 == 0:
                        print(f"evaluation step={steps} finished={finished} mean_step_reward={reward_sum/steps:.3f}")
            metrics = {key: val / max(steps, 1) for key, val in sums.items()}
            metrics["tilt_rms_rad"] = math.sqrt(metrics["tilt_rms_rad"])
            metrics["target_torque_rms_Nm"] = math.sqrt(torque_sq_sum / max(steps, 1))
            result = {"episodes_finished": finished, "terminated": fallen,
                      "termination_counts": dict(zip(("low_height", "tilt", "controller_failure", "timeout"), end_counts)),
                      "completion_fraction": end_counts[3] / max(finished, 1),
                      "metrics": metrics, "steps": steps, "mean_step_reward": reward_sum / max(steps, 1),
                      "nominal_only": nominal, "checkpoint": None if checkpoint is None else str(checkpoint)}
            if args.command == "evaluate":
                suffix = "nominal" if nominal else "policy"
                from datetime import datetime, timezone
                from uuid import uuid4
                result["seed"] = int(cfg["experiment"]["seed"])
                result["requested_episodes"] = int(args.episodes)
                batch_id = os.environ.get("LEGGED_EVALUATION_BATCH")
                if batch_id:
                    result["comparison_id"] = batch_id
                history = run / "evaluations"
                history.mkdir(exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                evaluation=history / f"{stamp}_{suffix}_{uuid4().hex[:8]}.json"
                write_json(evaluation, result)
                write_json(run / f"evaluation_{suffix}.json", result)
                publish_run(run, command=args.command, result_file=str(evaluation.relative_to(run)))
            print(json.dumps(result, indent=2))
    finally:
        mark_shutdown()
        wrapped.close()
