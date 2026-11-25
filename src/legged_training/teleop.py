"""Interactive single-robot teleoperation in Isaac Sim GUI or WebRTC stream.

Only called by `play --teleop keyboard` after AppLauncher starts.
The keyboard changes the *commanded twist*, never the joint actuator model.
"""
from __future__ import annotations

import math
import time


def keyboard_sensitivities(scenario: dict) -> tuple[float, float, float]:
    """Use the trained scenario's maximum command magnitudes as key speeds."""
    speeds = []
    for key in ("vx_range", "vy_range", "wz_range"):
        low, high = map(float, scenario[key])
        if not (math.isfinite(low) and math.isfinite(high) and low <= 0 <= high):
            raise ValueError(f"Teleop requires a finite {key} including zero")
        speed = max(abs(low), abs(high))
        if speed <= 0:
            raise ValueError(f"Teleop {key} must permit motion")
        speeds.append(speed)
    return tuple(speeds)


def run_keyboard_teleop(wrapped, *, policy, nominal_only: bool, app, realtime: bool = True):
    """Drive one simulated robot until the Kit window closes, K or Ctrl+C."""
    import torch
    from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
    from isaaclab.utils.math import quat_apply_inverse

    env = wrapped.unwrapped
    if env.num_envs != 1:
        raise ValueError("Keyboard teleop requires exactly one simulated robot")
    speeds = keyboard_sensitivities(env.cfg.experiment["scenario"])
    keyboard = Se2Keyboard(Se2KeyboardCfg(
        sim_device=str(wrapped.device),
        v_x_sensitivity=speeds[0],
        v_y_sensitivity=speeds[1],
        omega_z_sensitivity=speeds[2],
    ))
    reset_requested = [False]
    quit_requested = [False]
    keyboard.add_callback("R", lambda: reset_requested.__setitem__(0, True))
    keyboard.add_callback("K", lambda: quit_requested.__setitem__(0, True))
    env.enable_manual_commands()
    keyboard.reset()
    observations, _ = wrapped.reset()

    print("\n[teleop] Keyboard controls (focus Isaac Sim viewport / WebRTC client):")
    print("  Up / Down       : forward / reverse (vx)")
    print("  Left / Right    : +vy / -vy")
    print("  Z / X           : positive / negative yaw rate (wz)")
    print("  L               : zero all velocity commands")
    print("  R               : reset robot and zero command")
    print("  K               : quit teleoperation")
    print(f"[teleop] Command speeds: vx={speeds[0]:.3f} m/s, "
          f"vy={speeds[1]:.3f} m/s, wz={speeds[2]:.3f} rad/s")
    print(f"[teleop] Control mode: {'Static nominal' if nominal_only else 'RL residual checkpoint'}")
    print("[teleop] Ctrl+C in the launch terminal also stops the process.\n", flush=True)

    step = 0
    next_tick = time.perf_counter()
    try:
        with torch.inference_mode():
            while app.is_running() and not quit_requested[0]:
                if reset_requested[0]:
                    keyboard.reset()
                    observations, _ = wrapped.reset()
                    reset_requested[0] = False
                    print("[teleop] Robot reset.", flush=True)
                env.set_manual_command(keyboard.advance())
                # Rebuild observations after the keyboard command; the actor and
                # C++ controller must consume the same command in this tick.
                if not nominal_only:
                    updated = wrapped.get_observations()
                    observations = updated[0] if isinstance(updated, tuple) else updated
                actions = (torch.zeros((1, env.cfg.action_space), device=wrapped.device)
                           if nominal_only else policy(observations))
                observations, _, dones, _ = wrapped.step(actions)
                step += 1
                if bool(dones[0].item()):
                    # DirectRLEnv handles fall resets automatically. Do not
                    # keep moving on a previously held command after a fall.
                    keyboard.reset()
                    env.set_manual_command(torch.zeros(3, device=wrapped.device))
                    print("[teleop] Episode ended/reset; velocity commands cleared.", flush=True)
                if step % 50 == 0:
                    data = env.robot.data
                    vel_b = quat_apply_inverse(data.root_quat_w, data.root_lin_vel_w)
                    wz_b = quat_apply_inverse(data.root_quat_w, data.root_ang_vel_w)
                    target = env._commands[0].tolist()
                    measured = vel_b[0].tolist()
                    print(
                        f"[teleop] t={env.sim.current_time:.1f}s "
                        f"cmd=({target[0]:+.2f},{target[1]:+.2f},{target[2]:+.2f}) "
                        f"meas=({measured[0]:+.2f},{measured[1]:+.2f},"
                        f"{float(wz_b[0, 2]):+.2f})",
                        flush=True,
                    )
                if realtime:
                    next_tick += float(env.step_dt)
                    delay = next_tick - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -float(env.step_dt):
                        next_tick = time.perf_counter()
    except KeyboardInterrupt:
        print("\n[teleop] Interrupted by Ctrl+C.", flush=True)
    finally:
        # Leave the robot command at zero before shutting down the scene.
        keyboard.reset()
        env.set_manual_command(torch.zeros(3, device=wrapped.device))
        print("[teleop] Stopped.", flush=True)
