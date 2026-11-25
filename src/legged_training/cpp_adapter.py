"""Thin GPU/CPU boundary for the actual C++ batch controller.

The C++ runtime produces q/dq/kp/kd/tau feedforward. We evaluate HybridPD
exactly once here and apply ONLY efforts to Isaac Lab, with 0-gain actuators.
"""
from __future__ import annotations

import time

import numpy as np


class CppBatchAdapter:
    def __init__(self, urdf_path: str, semantics_path: str, runtime_yaml: str,
                 num_envs: int, dof: int, device, effort_limit: float, *, require_gait: bool = False):
        try:
            import legged_runtime
        except ImportError as exc:
            raise RuntimeError("legged_runtime pybind11 missing; build/install legged-runtime-cpp with LEGGED_RUNTIME_WITH_PYTHON=ON") from exc
        import torch
        self.torch = torch
        self.device = device
        self.num_envs = num_envs
        self.dof = dof
        self.effort_limit = float(effort_limit)
        self.controller = legged_runtime.BatchControlPipeline(
            urdf_path, semantics_path, num_envs, runtime_config_path=runtime_yaml
        )
        if self.controller.dof != dof or self.controller.num_envs != num_envs:
            raise ValueError("C++ controller/Isaac joint count mismatch")
        shape = (num_envs, dof)
        self.last_q = torch.zeros(shape, device=device)
        self.last_dq = torch.zeros(shape, device=device)
        self.last_kp = torch.zeros(shape, device=device)
        self.last_kd = torch.zeros(shape, device=device)
        self.last_ff = torch.zeros(shape, device=device)
        self.had_command = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.last_timing = {}
        self.require_gait = require_gait
        self.gait_phase = torch.zeros((num_envs, 4), device=device)
        self.nominal_contacts = torch.ones_like(self.gait_phase)
        self.last_torque = torch.zeros(shape, device=device)
        self.torque_saturated = torch.zeros(shape, dtype=torch.bool, device=device)

    @staticmethod
    def cpu(value):
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().contiguous().to(device="cpu", dtype=torch.float64).numpy()
        return np.ascontiguousarray(value, dtype=np.float64)

    def reset(self, indices):
        if len(indices):
            self.had_command[indices] = False
            self.failed[indices] = False
            self.last_q[indices] = 0
            self.last_dq[indices] = 0
            self.last_ff[indices] = 0
            self.gait_phase[indices] = 0
            self.nominal_contacts[indices] = 1
            self.last_torque[indices] = 0
            self.torque_saturated[indices] = False

    def step(self, *, time_s: float, q, dq, base_pos, base_rpy, base_vel, base_ang_vel,
             feet, contacts, cmd_vel, residual_q, reset_indices=(), residual_dq=None):
        torch = self.torch
        t0 = time.perf_counter()
        args = [self.cpu(x) for x in
                (q, dq, base_pos, base_rpy, base_vel, base_ang_vel,
                 feet, contacts, cmd_vel, residual_q)]
        kwargs = {"residual_q": args[9], "reset_indices": list(map(int, reset_indices))}
        if residual_dq is not None:
            kwargs["residual_dq"] = self.cpu(residual_dq)
        t1 = time.perf_counter()
        data = self.controller.step(float(time_s), *args[:9], **kwargs)
        t2 = time.perf_counter()
        converted = {k: torch.from_numpy(v).to(device=self.device)
                     for k, v in data.items()}
        t3 = time.perf_counter()
        if self.require_gait and not {"gait_phase", "nominal_contacts"} <= converted.keys():
            raise RuntimeError("Residual V2 requires updated legged-runtime-cpp Python bindings; rebuild them")
        if self.require_gait:
            self.gait_phase.copy_(converted["gait_phase"])
            self.nominal_contacts.copy_(converted["nominal_contacts"])
        updated = converted["updated"].bool()
        valid = converted["valid"].bool()
        failed = updated & ~valid
        self.failed |= failed
        good = updated & valid & ~self.failed
        mask = good[:, None]
        for key, stored in (
            ("q", self.last_q), ("dq", self.last_dq), ("kp", self.last_kp),
            ("kd", self.last_kd), ("tau", self.last_ff)
        ):
            stored[:] = torch.where(mask, converted[key], stored)
        self.had_command |= good
        # Actuator effort: C++ feeds forward torque, PD follows its q/dq.
        torque = (self.last_ff
                  + self.last_kp * (self.last_q - q)
                  + self.last_kd * (self.last_dq - dq))
        self.torque_saturated = (torque.abs() >= self.effort_limit) & (self.had_command & ~self.failed)[:, None]
        torque = torch.clamp(torque, -self.effort_limit, self.effort_limit)
        torque = torch.where((self.had_command & ~self.failed)[:, None],
                             torque, torch.zeros_like(torque))
        self.last_torque = torque
        self.last_timing = {
            "gpu_to_cpu_s": t1 - t0,
            "cpp_batch_s": t2 - t1,
            "cpu_to_gpu_s": t3 - t2,
            "total_s": t3 - t0,
        }
        return torque, self.failed.clone()
