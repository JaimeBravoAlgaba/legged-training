# legged-training

An **external Isaac Lab 2.3.x project** for training joint-position **Residual RL over the real C++ locomotion stack**. First experiment: `static_residual_flat` (12 residual joint offsets, Static force feedforward, PPO with RSL-RL). No gait/IK/Static reimplementation in Python.

> Status: **first integration implementation, not yet validated on an Isaac Lab GPU installation**. Offline CI checks Python/config contracts; the importer, simulator, C++ binding and PPO require a machine with Isaac Lab and all `legged-*` dependencies. Do not deploy a learned policy on physical hardware without separate safety validation.

## Architecture

```text
Isaac Lab scene (robot state, contacts, terrain)
  -> [canonical name mapping + CPU NumPy] -> legged_runtime.BatchControlPipeline
  -> C++ Gait + Footholds + Swing + IK + Static(-JᵀF)
  -> JointReferenceMux -> C++ ResidualMixer(q_nom + delta_q)
  -> C++ JointController -> [q, dq, kp, kd, tau_ff]
  -> HybridPD effort ONCE: kp*(q_ref-q)+kd*(dq_ref-dq)+tau_ff
  -> Isaac Lab torque-controlled explicit actuators -> simulation
                                     |
                                   RSL-RL PPO (residual_q)
```

The C++ binding supports a batch of independent environments with simulator time. `legged-training` does not require ROS 2. **RL source takeover** in Pedro's `legged-ros2` development branch is a separate deployment path, NOT used here.

## Supported versions

Code targets **Isaac Lab 2.3.x with RSL-RL 3.x** (`DirectRLEnv`, `RslRlVecEnvWrapper`, and RSL-RL 3's observation-group API). Versions outside that range are rejected or warned about. Isaac Lab 3.x requires API migration; do not assume cross-version compatibility. Run `legged-train doctor` first. The repo has no vendored Isaac Lab distribution.

## Installation

In the same environment as Isaac Lab and RSL-RL (the Python interpreter used by `IsaacLab/isaaclab.sh -p`):

```bash
mkdir -p ~/isaac_ws && cd ~/isaac_ws
git clone git@github.com:JaimeBravoAlgaba/legged-training.git
# Your legged C++ sources must already be available, e.g. ~/isaac_ws/legged_ws/src
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd legged-training
python -m pip install -e '.[test]'
# The binding must be compiled with LEGGED_RUNTIME_WITH_PYTHON=ON
# against the same Python interpreter and WITH_MPC=OFF is enough for Static:
cmake -S "$LEGGED_SRC/legged-runtime-cpp" -B /tmp/legged_runtime_py_build \
  -DLEGGED_RUNTIME_WITH_PYTHON=ON -DLEGGED_RUNTIME_WITH_MPC=OFF \
  -DLEGGED_JC_DIR="$LEGGED_SRC/legged-joint-controller-cpp"
cmake --build /tmp/legged_runtime_py_build -j 4
# Make legged_runtime*.so importable (prefer cmake install --prefix matching Python env).
export PYTHONPATH="/tmp/legged_runtime_py_build:$PYTHONPATH"
legged-train doctor
python -m unittest discover -s tests -v
```

This CMake example assumes the sibling libraries are discoverable through their normal CMake setup and yaml-cpp/pybind11 are installed. Adjust `-DLEGGED_*_DIR` to match your workspace if needed. **No root/robot motor control is performed.**

## Quick start (after the C++ binding builds)

```bash
legged-train list
legged-train assets --experiment static_residual_flat
legged-train smoke --experiment static_residual_flat --steps 300
legged-train train --experiment static_residual_flat --max-iterations 100
legged-train train --experiment static_residual_flat --num-envs 64
```

The C++ kinematic model comes from `legged-robot-description-cpp/robots/quadruped/robot.urdf`. This illustrative URDF has no inertial or collision tags, so **physics must come from** `legged-platform-cpp/models/illustrative_quadruped.xml`. `assets` strips its world-only decorations and converts the physically parameterized MJCF into a cached USD with Isaac Lab's `MjcfConverter`. Both sources remain owned by their original C++ repositories; no divergent hand-maintained robot model is copied.

For a saved run `outputs/static_residual_flat_YYYYMMDDTHHMMSSZ/`:

```bash
legged-train resume --run outputs/<run> --checkpoint latest --max-iterations 200
# Transfer weights to a NEW run, without restoring the original optimizer state:
legged-train finetune --experiment static_residual_flat --from-run outputs/<run> --max-iterations 200
legged-train evaluate --run outputs/<run> --episodes 16
legged-train evaluate --run outputs/<run> --nominal-only --episodes 16
legged-train play --run outputs/<run> --episodes 5
python -m pip install -e '.[export]'
legged-train export --run outputs/<run> --format onnx
```

The CLI `--max-iterations` on resume requests **additional** PPO iterations. Experiment run directories store configuration snapshots, Git SHAs, package versions, observation contract and checkpoints. Reusing an old run restores the stored YAML, not changed defaults in this repository.

## Native C++ controller YAML

`configs/controllers/static.yaml` is passed without reinterpretation to `legged-runtime-cpp::loadRuntimeConfig`:

```yaml
locomotion:
  control_mode: static
  contact_feedback: false
  stance_controller:
    mass_kg: 7.08
safety:
  allow_residual: true
  residual_max_q: 0.1
```

`contact_feedback: false` disables early/late contact feedback in the foot planner. **Static contact-force feedforward still uses measured support contacts**. The nominal control mode remains Static during training.

The first experiment uses `physics_hz=200`, `locomotion_hz=50`, `controller_hz=200`, `residual_hz=50`, action scale 0.1 rad. The Python bridge converts GPU tensors to CPU NumPy; **this incurs synchronization and may become expensive at high env counts**. Measure throughput before increasing `num_envs`.

## Data contracts and comparison

Actor observation order (`observation_contract.json`, 52 scalars):

1. base linear velocity in base frame (3)
2. base angular velocity in base frame (3)
3. gravity projection in base frame (3)
4. commanded vx/vy/wz (3)
5. measured q relative to default q (12)
6. measured dq (12)
7. four contact flags in semantic order (4)
8. previous normalized residual actions (12)

The residual actor outputs 12 normalized actions in [-1,1]; the Python bridge scales them to radians and the **C++ ResidualMixer** clips/fades them. The robot applies a single explicit torque `kp*(q_ref-q)+kd*(dq_ref-dq)+tau_ff` to zero-gain effort actuators; avoid duplicating this PD in Isaac Lab.

`--nominal-only` evaluates the same Static environment with zero residual action. Compare seeds, command distributions and episode lengths when reporting results. Export manifests include input/output contracts and action scales; ONNX export checks PyTorch/ONNX Runtime numerical parity.

## Limitations and next steps

- **GPU Isaac Lab smoke test and full PPO run are pending.** Offline checks do not prove simulation stability.
- The first prototype supports only illustrative quadruped, flat ground, PPO, Static and positional residuals; plugins for Kinematic/MPC, recovery, multiple terrains and Soberano_v0 are future work.
- The C++ pybind exposes final joint commands but not unmodified nominal q_ref, swing phases, nominal contact modes or diagnostics; these are not silently reconstructed in Python.
- The first policy assumes measured base velocity/contacts are available. Future deployment must provide compatible estimators and apply observation noise/randomization for sim-to-real.
- The first environment activates PhysX contact reporters on the imported robot and assumes the URDF importer preserves 12 joints and four foot bodies. It **fails early** if the model or contact sensor body names do not match.
- The explicit torque effort mapping and contact-sensor foot indexing must be validated against the specific Isaac Lab version before claiming sim-to-sim equivalence.
- Resume restores model/optimizer state through RSL-RL; fine-tuning starts a new run from actor/critic weights without restoring its optimizer. Exact physics RNG state is not currently serialized.
- The new project has no effect on `legged-ros2`, the physical motors or Pedro's development branches.

Official documentation: https://isaac-sim.github.io/IsaacLab/v2.3.2/source/tutorials/03_envs/create_direct_rl_env.html
