"""DirectRLEnv: real C++ Static controller plus residual joint offsets.

Targeted at Isaac Lab 2.3.x. Uses simulator states as inputs to the C++ batch
boundary; observations to actor are restricted to realistic robot signals.
"""
from __future__ import annotations

import math
import os
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_apply_inverse

from legged_training.contracts import ACTION_DIM, OBSERVATION_DIM, JOINT_DIM, split_residual, canonical_joint_names, reorder_indices
from legged_training.cpp_adapter import CppBatchAdapter
from legged_training.commands import mixture_weights, apply_mixture
from legged_training.foot_frames import foot_frame, foot_rigid_prim_paths


@configclass
class StaticResidualEnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 15.0
    action_space = ACTION_DIM
    observation_space = OBSERVATION_DIM
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200, render_interval=decimation)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=32, env_spacing=3.0, replicate_physics=True)
    robot_cfg: ArticulationCfg = ArticulationCfg(
        # DirectRLEnv instantiates Articulation explicitly; unlike assets owned
        # by InteractiveSceneCfg, {ENV_REGEX_NS} is not formatted automatically.
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/tmp/legged-training-asset-required.usd",
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.378),
            joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.5, ".*_calf_joint": -1.0},
        ),
        actuators={"efforts": IdealPDActuatorCfg(
            joint_names_expr=[".*"], effort_limit=30.0, stiffness=0.0, damping=0.0,
        )},
    )
    # Contact sensors are instantiated individually after the USD import:
    # MJCF body prims are nested, so a single /Robot/.* selector cannot see
    # all four feet. See _setup_scene() for USD hierarchy introspection.
    # Dynamically set from validated legged-training YAML before construction.
    experiment: dict = {}
    urdf_path: str = ""
    semantics_path: str = ""
    runtime_yaml: str = ""
    foot_body_names: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    action_scale_rad: float = 0.10
    action_scale_rad_s: float = 0.0
    effort_limit_nm: float = 30.0
    observation_version: int = 1
    ground_z_m: float = 0.0
    base_height_m: float = 0.378
    foot_radius_m: float = 0.028


class StaticResidualEnv(DirectRLEnv):
    cfg: StaticResidualEnvCfg

    def __init__(self, cfg: StaticResidualEnvCfg, render_mode=None, **kwargs):
        # Separate command RNG from PPO's network initialization. Identical seeds
        # and scenarios give comparable commanded velocities during evaluation.
        self._command_generator = torch.Generator(device=str(cfg.sim.device))
        self._command_generator.manual_seed(int(cfg.seed))
        super().__init__(cfg, render_mode, **kwargs)
        expected = canonical_joint_names(cfg.urdf_path)
        if len(expected) != ACTION_DIM or len(self.robot.joint_names) != ACTION_DIM:
            raise ValueError(f"Expected 12 movable joints, URDF={len(expected)} Isaac={len(self.robot.joint_names)}")
        self._joint_ids = list(reorder_indices(self.robot.joint_names, expected))
        # MJCF->USD may merge fixed terminal tip bodies with their calf parents.
        # Resolve each semantic URDF foot frame from the actual Isaac body list.
        self._foot_frames = [foot_frame(cfg.urdf_path, name, list(self.robot.body_names))
                             for name in cfg.foot_body_names]
        # Foot sensor order follows cfg.foot_body_names, independent of USD order.
        for tip, sensor, (_, _, parent) in zip(cfg.foot_body_names, self.foot_sensors, self._foot_frames):
            if sensor.num_bodies != 1 or list(sensor.body_names) != [parent]:
                raise RuntimeError(
                    f"Foot {tip}: expected one contact body {parent}, "
                    f"found {list(sensor.body_names)}"
                )
        self._foot_offsets = [
            torch.tensor(offset, device=self.device, dtype=self.robot.data.body_pos_w.dtype)
            for _, offset, _ in self._foot_frames
        ]
        self._canonical_names = expected
        self._default_q = self.robot.data.default_joint_pos[:, self._joint_ids]
        self._actions = torch.zeros((self.num_envs, cfg.action_space), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._action_change = torch.zeros_like(self._actions)
        self._commands = torch.zeros((self.num_envs, 3), device=self.device)
        self._command_mixture = mixture_weights(cfg.experiment["scenario"])
        # Shared roll/pitch/height command for native input, observations and reward.
        self._posture = torch.zeros_like(self._commands)
        self._posture[:, 2] = cfg.base_height_m - cfg.foot_radius_m
        # Enabled only by interactive play. Training/evaluation retain the
        # original randomized command distribution.
        self._manual_commands_enabled = False
        self._pending_resets: list[int] = []
        self._last_failure = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_sample_step = -1
        self._raw_saturation = torch.zeros_like(self._actions, dtype=torch.bool)
        self._last_end = torch.zeros((self.num_envs, 4), dtype=torch.bool, device=self.device)
        self._end_counts = torch.zeros(2, device=self.device)
        self.adapter = CppBatchAdapter(cfg.urdf_path, cfg.semantics_path, cfg.runtime_yaml,
                                       self.num_envs, ACTION_DIM, self.device, cfg.effort_limit_nm,
                                       require_gait=cfg.observation_version == 2)

    def _setup_scene(self):
        trace = os.environ.get("LEGGED_DEBUG_STARTUP") == "1"
        if trace:
            print("[legged-training][startup] creating robot articulation", flush=True)
        self.robot = Articulation(self.cfg.robot_cfg)
        friction = float(self.cfg.experiment["scenario"].get("friction", 0.8))
        if not 0.0 < friction <= 5.0:
            raise ValueError("scenario.friction must be in (0,5]")
        if trace:
            print("[legged-training][startup] spawning ground plane", flush=True)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction)))
        # Isaac Sim's MJCF importer nests articulated bodies several USD
        # levels below Robot. ContactSensor's regex can match only sibling
        # rigid bodies under one parent, not the entire descendant subtree.
        # Resolve four exact rigid-body paths and create one sensor per foot.
        from pxr import PhysxSchema, Usd, UsdPhysics
        from isaaclab.sim.utils import get_current_stage

        stage = get_current_stage()
        source_env = self.scene.env_prim_paths[0]
        source_robot = stage.GetPrimAtPath(source_env + "/Robot")
        if not source_robot.IsValid():
            raise RuntimeError(f"USD robot prim is missing: {source_env}/Robot")
        rigid_paths = [
            str(prim.GetPath())
            for prim in Usd.PrimRange(source_robot)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        try:
            contact_paths = foot_rigid_prim_paths(
                self.cfg.urdf_path, self.cfg.foot_body_names, rigid_paths
            )
        except ValueError as exc:
            raise RuntimeError(
                f"Cannot resolve semantic foot rigid bodies from MJCF USD: {exc}; "
                f"available rigid bodies: {rigid_paths}"
            ) from exc
        # Apply the reporter API on the original scene before cloning, so all
        # environments inherit it regardless of the USD importer defaults.
        for path in contact_paths:
            rigid_prim = stage.GetPrimAtPath(path)
            if not rigid_prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(rigid_prim)
        if trace:
            print(f"[legged-training][startup] foot contact bodies: {contact_paths}", flush=True)
            print("[legged-training][startup] cloning environments", flush=True)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        if trace:
            print("[legged-training][startup] registering articulation and contact sensors", flush=True)
        self.scene.articulations["robot"] = self.robot
        self.foot_sensors = []
        for tip, path in zip(self.cfg.foot_body_names, contact_paths):
            if not path.startswith(source_env + "/"):
                raise RuntimeError(f"Foot contact prim outside source environment: {path}")
            pattern = self.scene.env_regex_ns + path[len(source_env):]
            sensor = ContactSensor(ContactSensorCfg(
                prim_path=pattern, update_period=0.0, history_length=1,
            ))
            self.foot_sensors.append(sensor)
            self.scene.sensors[f"foot_{tip}"] = sensor
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)
        if trace:
            print("[legged-training][startup] setup_scene complete", flush=True)

    def _sample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        scenario = self.cfg.experiment["scenario"]
        for i, axis in enumerate(("vx_range", "vy_range", "wz_range")):
            low, high = map(float, scenario[axis])
            self._commands[env_ids, i] = low + (high - low) * torch.rand(len(env_ids), device=self.device, generator=self._command_generator)
        if self._command_mixture is not None:
            draws = torch.rand(len(env_ids), device=self.device, generator=self._command_generator)
            self._commands[env_ids] = apply_mixture(self._commands[env_ids], draws, self._command_mixture)

    def enable_manual_commands(self) -> None:
        """Disable randomized commands for GUI/streamed SE(2) teleoperation."""
        self._manual_commands_enabled = True
        self._commands.zero_()

    def set_manual_command(self, command: torch.Tensor) -> None:
        """Set one body-frame (vx, vy, wz) command for the single play robot."""
        if not self._manual_commands_enabled or self.num_envs != 1:
            raise RuntimeError("Manual commands require one interactive environment")
        command = torch.as_tensor(command, device=self.device, dtype=self._commands.dtype)
        if command.shape != (3,) or not bool(torch.isfinite(command).all()):
            raise ValueError("Teleop requires a finite velocity vector [vx, vy, wz]")
        scenario = self.cfg.experiment["scenario"]
        for i, axis in enumerate(("vx_range", "vy_range", "wz_range")):
            low, high = map(float, scenario[axis])
            self._commands[0, i] = torch.clamp(command[i], low, high)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._raw_saturation = actions.abs() > 1.0
        self._actions = torch.clamp(actions, -1.0, 1.0).clone()
        self._action_change = self._actions - self._previous_actions
        self._previous_actions = self._actions.clone()
        interval = max(1, round(float(self.cfg.experiment["scenario"]["resample_s"]) /
                                 (self.cfg.decimation * self.cfg.sim.dt)))
        if self.cfg.observation_version == 1 and not self._manual_commands_enabled and int(self.common_step_counter) % interval == 0:
            self._sample_commands(torch.arange(self.num_envs, device=self.device))

    def _state_tensors(self):
        data = self.robot.data
        q = data.joint_pos[:, self._joint_ids]
        dq = data.joint_vel[:, self._joint_ids]
        root_quat = data.root_quat_w
        roll, pitch, yaw = euler_xyz_from_quat(root_quat)
        rpy = torch.stack((roll, pitch, yaw), dim=1)
        base_pos = data.root_pos_w
        base_vel = data.root_lin_vel_w
        base_ang_vel = data.root_ang_vel_w
        feet = torch.stack([
            data.body_pos_w[:, body_id, :] +
            quat_apply(data.body_quat_w[:, body_id, :],
                        offset.unsqueeze(0).expand(self.num_envs, -1))
            for (body_id, _, _), offset in zip(self._foot_frames, self._foot_offsets)
        ], dim=1)
        forces = torch.stack(
            [sensor.data.net_forces_w[:, 0, :] for sensor in self.foot_sensors], dim=1
        )
        threshold = float(self.cfg.experiment["scenario"]["contact_force_threshold_n"])
        contacts = (torch.linalg.vector_norm(forces, dim=-1) > threshold).float()
        cmd = torch.cat((self._commands, self._posture), dim=1)
        return q, dq, base_pos, rpy, base_vel, base_ang_vel, feet, contacts, cmd

    def _apply_action(self):
        q, dq, pos, rpy, vel, ang, feet, contacts, cmd = self._state_tensors()
        resets = self._pending_resets
        self._pending_resets = []
        if resets:
            self.adapter.reset(resets)
        residual_q, residual_dq = split_residual(self._actions, self.cfg.action_scale_rad, self.cfg.action_scale_rad_s)
        torque, failed = self.adapter.step(
            time_s=float(self.sim.current_time),
            q=q, dq=dq, base_pos=pos, base_rpy=rpy, base_vel=vel,
            base_ang_vel=ang, feet=feet, contacts=contacts, cmd_vel=cmd,
            residual_q=residual_q, residual_dq=residual_dq,
            reset_indices=resets,
        )
        self._last_failure |= failed
        # No implicit PD: effort target is the full HybridPD computation.
        self.robot.set_joint_effort_target(torque, joint_ids=self._joint_ids)
        if getattr(self, "_studio_metrics_enabled", False):
            self._studio_effort_target = torque.detach()

    def _get_observations(self) -> dict:
        data = self.robot.data
        quat = data.root_quat_w
        base_v_b = quat_apply_inverse(quat, data.root_lin_vel_w)
        base_w_b = quat_apply_inverse(quat, data.root_ang_vel_w)
        gravity_b = data.projected_gravity_b
        q, dq, _, _, _, _, _, contacts, cmd = self._state_tensors()
        if self.cfg.observation_version == 2:
            # Resample before inference, never between the observation and its action.
            step = int(self.common_step_counter)
            interval = max(1, round(float(self.cfg.experiment["scenario"]["resample_s"]) / self.step_dt))
            if not self._manual_commands_enabled and step % interval == 0 and step != self._last_sample_step:
                self._sample_commands(torch.arange(self.num_envs, device=self.device))
                self._last_sample_step = step
            phase = 2.0 * math.pi * self.adapter.gait_phase
            height = (data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]).unsqueeze(1)
            target = cmd[:, 5:6] + self.cfg.ground_z_m
            obs = torch.cat((base_v_b, base_w_b, gravity_b, height,
                             q - self._default_q, dq, contacts,
                             self._commands, target, cmd[:, 3:5],
                             phase.sin(), phase.cos(), self.adapter.nominal_contacts,
                             self._previous_actions), dim=-1)
            if obs.shape[1] != self.cfg.observation_space:
                raise RuntimeError("V2 observation dimension mismatch")
            return {"policy": obs}
        obs = torch.cat((
            base_v_b, base_w_b, gravity_b, self._commands,
            q - self._default_q, dq, contacts, self._previous_actions,
        ), dim=-1)
        if obs.shape[1] != OBSERVATION_DIM:
            raise RuntimeError(f"Actor observations {obs.shape[1]} != {OBSERVATION_DIM}")
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        d = self.robot.data
        vel_b = quat_apply_inverse(d.root_quat_w, d.root_lin_vel_w)
        ang_b = quat_apply_inverse(d.root_quat_w, d.root_ang_vel_w)
        w = self.cfg.experiment["rewards"]
        z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        if self.cfg.observation_version == 2:
            return self._rewards_v2(d, vel_b, ang_b, z, w)
        tracking_xy = torch.exp(-torch.sum(torch.square(self._commands[:, :2] - vel_b[:, :2]), dim=1) / 0.25)
        tracking_yaw = torch.exp(-torch.square(self._commands[:, 2] - ang_b[:, 2]) / 0.25)
        upright = torch.clamp(-d.projected_gravity_b[:, 2], -1.0, 1.0)
        height = torch.exp(-torch.square(z - self.cfg.base_height_m) / 0.04)
        score = (float(w["velocity_tracking"]) * tracking_xy
                 + float(w["yaw_tracking"]) * tracking_yaw
                 + float(w["upright"]) * upright
                 + float(w["height_tracking"]) * height
                 + float(w["residual_penalty"]) * torch.sum(self._actions**2, dim=1)
                 + float(w["residual_rate_penalty"]) * torch.sum(self._action_change**2, dim=1))
        if getattr(self, "_studio_metrics_enabled", False):
            # RSL-RL aggregates extras["log"] over rollout steps; use fresh GPU
            # scalar tensors and avoid explicit .item() / .cpu() in this path.
            dt = self.cfg.decimation * self.cfg.sim.dt
            residual = self._actions * float(self.cfg.action_scale_rad)
            tilt = torch.acos(torch.clamp(upright, -1.0, 1.0))
            log = {
                "Locomotion/vx_abs_error_mps": (vel_b[:, 0]-self._commands[:, 0]).abs().mean(),
                "Locomotion/vy_abs_error_mps": (vel_b[:, 1]-self._commands[:, 1]).abs().mean(),
                "Locomotion/wz_abs_error_radps": (ang_b[:, 2]-self._commands[:, 2]).abs().mean(),
                "Locomotion/height_abs_error_m": (z-self.cfg.base_height_m).abs().mean(),
                "Locomotion/mean_step_tilt_rms_rad": tilt.square().mean().sqrt(),
                "Locomotion/controller_failure_fraction": self._last_failure.float().mean(),
                "Residual/commanded_rms_rad": residual.square().mean().sqrt(),
                "Residual/commanded_max_abs_rad": residual.abs().max(),
                "Reward/velocity_tracking": float(w["velocity_tracking"])*tracking_xy.mean()*dt,
                "Reward/yaw_tracking": float(w["yaw_tracking"])*tracking_yaw.mean()*dt,
                "Reward/upright": float(w["upright"])*upright.mean()*dt,
                "Reward/height_tracking": float(w["height_tracking"])*height.mean()*dt,
                "Reward/residual_penalty": float(w["residual_penalty"])*self._actions.square().sum(dim=1).mean()*dt,
                "Reward/residual_rate_penalty": float(w["residual_rate_penalty"])*self._action_change.square().sum(dim=1).mean()*dt,
            }
            torque = getattr(self, "_studio_effort_target", None)
            if torque is not None:
                log["Effort/target_rms_Nm"] = torque.square().mean().sqrt()
                log["Effort/target_max_abs_Nm"] = torque.abs().max()
            # Timing values are already calculated by the adapter.
            for key in ("cpp_batch", "gpu_to_cpu", "cpu_to_gpu"):
                value = self.adapter.last_timing.get(key + "_s")
                if value is not None:
                    log["Timing/" + key + "_ms"] = float(value)*1000
            self.extras["log"] = log
        # Integrate over the control time to keep reward scale episode-length independent.
        return score * (self.cfg.decimation * self.cfg.sim.dt)

    def _rewards_v2(self, data, vel_b, ang_b, z, w):
        dt = self.step_dt
        sigma = w["sigmas"]
        target_height = self._posture[:, 2] + self.cfg.ground_z_m
        roll, pitch = self._posture[:, 0], self._posture[:, 1]
        # R = Rz(yaw) Ry(pitch) Rx(roll), g_B = R^T [0,0,-1].
        gravity_target = torch.stack((pitch.sin(), -roll.sin()*pitch.cos(),
                                      -roll.cos()*pitch.cos()), dim=1)
        gravity_error = data.projected_gravity_b - gravity_target
        dv = self._commands[:, :2] - vel_b[:, :2]
        dw = self._commands[:, 2] - ang_b[:, 2]
        dh = target_height - z
        terms = {
            "velocity_tracking": torch.exp(-dv.square().sum(dim=1) / sigma["velocity_tracking"]**2),
            "yaw_tracking": torch.exp(-dw.square() / sigma["yaw_tracking"]**2),
            "upright": torch.exp(-gravity_error.square().sum(dim=1) / sigma["upright"]**2),
            "height_tracking": torch.exp(-dh.square() / sigma["height_tracking"]**2),
            "residual_penalty": self._actions[:, :JOINT_DIM].square().sum(dim=1),
            "residual_rate_penalty": (self._action_change[:, :JOINT_DIM] * self.cfg.action_scale_rad / dt).square().sum(dim=1),
            "torque_penalty": self.adapter.last_torque.square().sum(dim=1),
        }
        if self.cfg.action_space == 2*JOINT_DIM:
            terms["residual_velocity_penalty"] = self._actions[:, JOINT_DIM:].square().sum(dim=1)
            terms["residual_velocity_rate_penalty"] = (self._action_change[:, JOINT_DIM:] * self.cfg.action_scale_rad_s / dt).square().sum(dim=1)
        weighted = {key: value * float(w[key]) * dt for key, value in terms.items()}
        physical = (self._last_end[:, 0] | self._last_end[:, 1]) & ~self._last_end[:, 2]
        weighted["termination_penalty"] = physical.float() * float(w["termination_penalty"])
        reward = sum(weighted.values())
        if getattr(self, "_studio_metrics_enabled", False):
            tilt = torch.acos(torch.clamp(-data.projected_gravity_b[:, 2], -1., 1.))
            residual, residual_dq = split_residual(self._actions, self.cfg.action_scale_rad, self.cfg.action_scale_rad_s)
            torque = self.adapter.last_torque
            self._end_counts += torch.stack((self._last_end.any(dim=1).sum(), self._last_end[:, 3].sum())).float()
            log = {
                "Learning/mean_step_reward": reward.mean(),
                "Locomotion/vx_abs_error_mps": dv[:, 0].abs().mean(),
                "Locomotion/vy_abs_error_mps": dv[:, 1].abs().mean(),
                "Locomotion/wz_abs_error_radps": dw.abs().mean(),
                "Locomotion/height_abs_error_m": dh.abs().mean(),
                "Locomotion/mean_step_tilt_rms_rad": tilt.square().mean().sqrt(),
                "Locomotion/orientation_error": gravity_error.norm(dim=1).mean(),
                "Residual/commanded_rms_rad": residual.square().mean().sqrt(),
                "Residual/commanded_max_abs_rad": residual.abs().max(),
                "Residual/raw_action_saturated_fraction": self._raw_saturation[:, :JOINT_DIM].float().mean(),
                "Effort/target_rms_Nm": torque.square().mean().sqrt(),
                "Effort/target_max_abs_Nm": torque.abs().max(),
                "Effort/target_saturated_fraction": self.adapter.torque_saturated.float().mean(),
                "Termination/completed_fraction_cumulative": self._end_counts[1] / self._end_counts[0].clamp_min(1),
            }
            if residual_dq is not None:
                log.update({"Residual/velocity_rms_rad_s": residual_dq.square().mean().sqrt(),
                            "Residual/velocity_max_abs_rad_s": residual_dq.abs().max(),
                            "Residual/velocity_raw_saturated_fraction": self._raw_saturation[:, JOINT_DIM:].float().mean()})
            for index, name in enumerate(("low_height", "tilt", "controller_failure", "timeout")):
                log["Termination/" + name + "_fraction_per_step"] = self._last_end[:, index].float().mean()
            for key, value in weighted.items():
                log["Reward/" + key] = value.mean()
            for key in ("cpp_batch", "gpu_to_cpu", "cpu_to_gpu"):
                log["Timing/" + key + "_ms"] = float(self.adapter.last_timing.get(key + "_s", 0)) * 1000
            self.extras["log"] = log
            self._last_step_metrics = log  # pre-reset measurements for evaluation
        return reward

    def _get_dones(self):
        pos = self.robot.data.root_pos_w
        tilt = torch.acos(torch.clamp(-self.robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
        limits = self.cfg.experiment["termination"]
        too_low = pos[:, 2] - self.scene.env_origins[:, 2] < float(limits["min_height_m"])
        too_tilted = tilt > float(limits["max_tilt_rad"])
        invalid = self._last_failure
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = too_low | too_tilted | invalid
        self._last_end = torch.stack((too_low, too_tilted, invalid, time_out & ~terminated), dim=1)
        return terminated, (time_out & ~terminated) if self.cfg.observation_version == 2 else time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        q = self.robot.data.default_joint_pos[env_ids].clone()
        dq = self.robot.data.default_joint_vel[env_ids].clone()
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(q, dq, None, env_ids)
        if hasattr(self, "_pending_resets"):
            ids = env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
            self._pending_resets.extend(int(x) for x in ids)
            self._previous_actions[env_ids] = 0
            self._actions[env_ids] = 0
            self._raw_saturation[env_ids] = False
            self.adapter.reset(ids)
            self._action_change[env_ids] = 0
            self._last_failure[env_ids] = False
            if self._manual_commands_enabled:
                self._commands[env_ids] = 0.0
            else:
                self._sample_commands(env_ids)
