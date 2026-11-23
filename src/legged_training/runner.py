"""Isaac Lab + RSL-RL execution. Imported only after AppLauncher has started."""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from . import TASK_ID
from .assets import prepare_asset
from .contracts import OBSERVATION_DIM, ACTION_DIM, canonical_joint_names, observation_contract
from .envs.static_residual_env import StaticResidualEnvCfg
from .provenance import initialize_run
from .checkpoint import select_checkpoint
from .settings import load_yaml, robot_paths, write_json
from .tasks import register_tasks


def make_environment(cfg: dict, src: Path):
    register_tasks()
    paths = robot_paths(cfg, src)
    usd = prepare_asset(cfg, src)
    r = cfg["_robot"]
    env_cfg = StaticResidualEnvCfg()
    sim = cfg["simulation"]
    env_cfg.scene.num_envs = int(sim["num_envs"])
    env_cfg.sim.dt = 1.0 / float(sim["physics_hz"])
    env_cfg.sim.device = str(sim.get("device", "cuda:0"))
    env_cfg.decimation = int(round(float(sim["physics_hz"]) / float(cfg["policy"]["frequency_hz"])))
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = float(sim["episode_length_s"])
    env_cfg.seed = int(cfg["experiment"]["seed"])
    env_cfg.urdf_path = str(paths["urdf"])
    env_cfg.semantics_path = str(paths["semantics"])
    env_cfg.runtime_yaml = cfg["_paths"]["runtime"]
    env_cfg.experiment = {key: value for key, value in cfg.items() if not key.startswith("_")}
    env_cfg.foot_body_names = tuple(r["foot_body_names"])
    env_cfg.action_scale_rad = float(cfg["policy"]["action_scale_rad"])
    env_cfg.base_height_m = float(r["base_height_m"])
    env_cfg.foot_radius_m = float(r["foot_radius_m"])
    env_cfg.effort_limit_nm = float(r["effort_limit_nm"])
    env_cfg.robot_cfg.spawn.usd_path = str(usd)
    env_cfg.robot_cfg.init_state.pos = (0.0, 0.0, env_cfg.base_height_m)
    for part, angle in r["initial_joint_angles"].items():
        env_cfg.robot_cfg.init_state.joint_pos[f".*_{part}_joint"] = float(angle)
    env_cfg.robot_cfg.actuators["efforts"].effort_limit = env_cfg.effort_limit_nm
    return gym.make(TASK_ID, cfg=env_cfg)


def execute(args, cfg: dict, src: Path):
    if args.command in ("train", "smoke"):
        run = initialize_run(cfg, src)
    else:
        run = Path(args.run).resolve()
    if args.command == "play":
        cfg["simulation"]["num_envs"] = 1
    env = make_environment(cfg, src)
    if args.command == "smoke":
        finished = 0
        failures = 0
        totals = []
        try:
            env.reset()
            for i in range(args.steps):
                actions = torch.zeros((env.unwrapped.num_envs, ACTION_DIM), device=env.unwrapped.device)
                _, reward, terminated, truncated, _ = env.step(actions)
                if not torch.all(torch.isfinite(reward)):
                    raise RuntimeError(f"Non-finite reward at smoke step {i}")
                failures += int(env.unwrapped._last_failure.sum().item())
                finished += int((terminated | truncated).sum().item())
                totals.append(float(reward.mean().item()))
            result = {"steps": args.steps, "num_envs": env.unwrapped.num_envs,
                      "episodes_completed": finished, "invalid_controller_steps": failures,
                      "mean_reward": sum(totals) / max(len(totals), 1)}
            write_json(run / "smoke.json", result)
            print(json.dumps(result, indent=2))
            if failures:
                raise RuntimeError(f"C++ controller produced invalid commands in smoke test: {failures}")
        finally:
            env.close()
        return
    wrapped = RslRlVecEnvWrapper(env)
    train_cfg = load_yaml(cfg["_paths"]["agent"])
    train_cfg["seed"] = int(cfg["experiment"]["seed"])
    # RSL-RL 4 changed the observation-group contract; the v1 project pins 2/3.
    import importlib.metadata
    version = importlib.metadata.version("rsl-rl-lib")
    if int(version.split(".")[0]) >= 4:
        raise RuntimeError("RSL-RL >=4 requires migration of obs_groups; use RSL-RL 2/3 with Isaac Lab 2.3")
    torch.manual_seed(train_cfg["seed"])
    torch.cuda.manual_seed_all(train_cfg["seed"])
    device = str(cfg["simulation"].get("device", "cuda:0"))
    baseline = args.command in ("evaluate", "play") and bool(args.nominal_only)
    runner = None if baseline else OnPolicyRunner(wrapped, train_cfg, log_dir=str(run), device=device)
    checkpoint = None
    try:
        if args.command in ("resume", "evaluate", "play") and not baseline:
            checkpoint = select_checkpoint(run, args.checkpoint)
            runner.load(str(checkpoint))
            print(f"Loaded checkpoint: {checkpoint}")
        if args.command in ("train", "resume"):
            iterations = args.max_iterations or cfg["agent"]["max_iterations"]
            if args.command == "resume" and iterations <= 0:
                raise ValueError("resume requires a positive iteration count")
            runner.learn(num_learning_iterations=int(iterations), init_at_random_ep_len=True)
            print(f"Run output: {run}")
        else:
            nominal = bool(args.nominal_only)
            if nominal and args.command == "evaluate":
                # Evaluation can compare Static baseline with a saved policy.
                pass
            policy = None if baseline else runner.get_inference_policy(device=wrapped.device)
            observations, _ = wrapped.get_observations()
            finished = 0
            reward_sum = 0.0
            steps = 0
            fallen = 0
            last_error = []
            max_steps = max(100, int(args.episodes * float(cfg["simulation"]["episode_length_s"]) /
                                     (env.unwrapped.step_dt) * 3))
            with torch.inference_mode():
                while finished < args.episodes and steps < max_steps:
                    actions = torch.zeros((wrapped.num_envs, ACTION_DIM), device=wrapped.device) if nominal else policy(observations)
                    observations, rewards, dones, infos = wrapped.step(actions)
                    reward_sum += float(rewards.float().mean().item())
                    steps += 1
                    term = env.unwrapped.reset_terminated
                    timeouts = env.unwrapped.reset_time_outs
                    fallen += int(term.sum().item())
                    finished += int(dones.sum().item())
                    if steps % 100 == 0:
                        print(f"evaluation step={steps} finished={finished} mean_step_reward={reward_sum/steps:.3f}")
            result = {"episodes_finished": finished, "terminated": fallen,
                      "steps": steps, "mean_step_reward": reward_sum / max(steps, 1),
                      "nominal_only": nominal, "checkpoint": None if checkpoint is None else str(checkpoint)}
            if args.command == "evaluate":
                suffix = "nominal" if nominal else "policy"
                write_json(run / f"evaluation_{suffix}.json", result)
            print(json.dumps(result, indent=2))
    finally:
        wrapped.close()
