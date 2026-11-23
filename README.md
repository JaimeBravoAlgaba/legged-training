# legged-training

An **external Isaac Lab 2.3.x project** for training joint-position **Residual RL over the real C++ locomotion stack**. First experiment: `static_residual_flat` (12 residual joint offsets, Static force feedforward, PPO with RSL-RL). No gait/IK/Static reimplementation in Python.

> Status: **GPU integration validated (2026-11-23)** on Isaac Sim 5.1 / Isaac Lab 2.3.2: C++ Static smoke, nominal evaluation and a 32-environment 10-iteration PPO training run succeeded. This is not proof of converged policy performance or sim-to-real safety; do not deploy a learned policy to physical hardware without separate validation.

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

Tested stack: **Isaac Sim 5.1.0, Isaac Lab source v2.3.2, RSL-RL 3.0.1, Python 3.11, Torch 2.7.0+cu128**, using `DirectRLEnv` and `RslRlVecEnvWrapper`. The `isaaclab` installed distribution may report `0.48.0`, distinct from the source release tag. Versions outside this configuration are not fully validated; Isaac Lab 3.x requires API migration. Run `legged-train doctor` first. Isaac Sim/Lab are not vendored.

## Installation (Conda + Isaac Sim 5.1 + Isaac Lab 2.3.2)

This is the **validated Linux/Conda setup** for our external Isaac Lab project
(Ubuntu 22.04, Python 3.11, Isaac Sim 5.1, Isaac Lab source checkout
`v2.3.2`, CUDA-enabled PyTorch 2.7.0+cu128, RSL-RL 3.0.1).
It also works over SSH using headless Isaac Sim. No ROS 2, robot SDK or
physical motors are required.

The script `scripts/install.sh` installs **this project and the eight C++
source repositories**, not NVIDIA's Isaac Sim/Isaac Lab distribution. Install
Isaac Lab into an existing Conda environment first; keep the same active
Python interpreter for every subsequent command.

### 1. Install NVIDIA Isaac Sim and Isaac Lab into Conda (fresh machine)

Check the [official Isaac Lab v2.3.2 pip installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html)
for system/GPU requirements and the current NVIDIA EULA. On Ubuntu
22.04 with a compatible NVIDIA GPU/driver:

```bash
# Ubuntu C++ prerequisites (also available via scripts/install.sh --with-apt)
sudo apt-get update
sudo apt-get install -y git build-essential cmake pkg-config liburdfdom-dev libyaml-cpp-dev

# Install Miniconda first if conda is not available.
conda create -n isaaclab python=3.11 -y
conda activate isaaclab

# Isaac Sim 5.1 Python wheels (download may be large).
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# Matching CUDA-enabled PyTorch on Linux x86_64, per upstream instructions.
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

mkdir -p ~/isaac_ws
cd ~/isaac_ws
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab

# Install Isaac Lab Python extensions and its RSL-RL integration.
./isaaclab.sh -i rsl_rl
```

**Version note:** Isaac Lab `v2.3.2` may install a newer RSL-RL 3.x
(e.g. 3.1.2). Our pipeline was exercised with **`rsl-rl-lib==3.0.1`**;
`scripts/install.sh` deliberately pins *only* that Python package to
3.0.1 with `--no-deps`, without upgrading/downgrading Torch, CUDA,
Isaac Sim or Isaac Lab. The locally installed `isaaclab` Python package
may display a release number such as `0.48.0` despite using the
Isaac Lab `v2.3.2` source tree; `doctor` may warn, but do not confuse
that metadata with the Git checkout tag.

If Isaac Lab and the `isaaclab` Conda environment are already working
(as on `imperial`), **skip this section** and proceed to step 2.
On first launch, NVIDIA may request interactive EULA acceptance and
download additional Kit extensions.

### 2. Install legged-training + native C++ stack

Access to `JaimeBravoAlgaba`'s private `legged-*` repositories is
required. SSH clone URLs are used by default; configure your GitHub SSH
credentials or set `LEGGED_GIT_BASE=https://github.com/JaimeBravoAlgaba`
if your account authenticates via HTTPS.

```bash
conda activate isaaclab
cd ~/isaac_ws
git clone git@github.com:JaimeBravoAlgaba/legged-training.git
cd legged-training

# Clone missing C++ repos into ~/isaac_ws/legged_ws/src;
# build legged_runtime pybind11; install both editable packages;
# pin RSL-RL 3.0.1; run doctor and native/Python tests.
bash scripts/install.sh

# For a newly provisioned machine without apt prerequisites, use:
# bash scripts/install.sh --with-apt

# Optional: run a one-robot, one-step headless Isaac Sim integration test.
# bash scripts/install.sh --smoke
```

The eight sibling sources installed/reused by the script:

```text
~/isaac_ws/
├── IsaacLab/                       # upstream checkout v2.3.2
├── legged-training/                # this repository
└── legged_ws/src/
    ├── legged-robot-description-cpp/
    ├── leg-kinematics-cpp/
    ├── legged-reference-generator-cpp/
    ├── legged-state-estimator-cpp/
    ├── legged-locomotion-cpp/
    ├── legged-joint-controller-cpp/
    ├── legged-platform-cpp/
    └── legged-runtime-cpp/
```

The native `legged-runtime-cpp` extension uses its own
`pyproject.toml` / `scikit-build-core` / `pybind11`:
`python -m pip install --no-deps -e "$LEGGED_SRC/legged-runtime-cpp"`.
Optional MPC, MuJoCo, Go2 and physical-hardware build paths remain OFF
by default. **Do not use** the old manual `cmake -B /tmp` +
`PYTHONPATH` workaround.

The installer never discards local Git changes or pulls existing clones.
To reuse existing checkouts, use `bash scripts/install.sh --skip-clone`.
Use `--skip-tests` to omit unittests and `--help` for all options.
For nonstandard directories, set `ISAAC_WS` or `LEGGED_SRC` before
running the installer; set `ISAAC_CONDA_ENV` if your Conda environment
is not called `isaaclab`.

**Every new SSH session** must activate Conda and export the C++ source path
(the script runs in a child shell and cannot persist environment variables
in the terminal that invoked it):

```bash
conda activate isaaclab
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd ~/isaac_ws/legged-training
legged-train doctor
python -m unittest discover -s tests -v
```

### 3. Verify Isaac Lab physics and native Static control

```bash
conda activate isaaclab
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd ~/isaac_ws/legged-training

legged-train list

# First conversion only (cached on later runs):
legged-train assets --experiment static_residual_flat

# Integration smoke test: 4 environments x 300 policy steps = 6 simulated s each.
legged-train smoke --experiment static_residual_flat --num-envs 4 --steps 300
```

The illustrative URDF (`legged-robot-description-cpp/robots/quadruped/robot.urdf`)
provides C++ kinematics but has no physical inertial/collision tags. Physics
comes from `legged-platform-cpp/models/illustrative_quadruped.xml`;
the `assets` command converts that MJCF to a cached USD. The
Isaac Sim 5.1 compatibility fixes are integrated: enable the headless
MJCF importer, select `/base_link/base_link` as the articulation root,
resolve nested rigid-body paths and attach individual PhysX contact reporters
for FL/FR/RL/RR. No manual USD editing is necessary.

### 4. Train, evaluate, resume (SSH/headless supported)

```bash
conda activate isaaclab
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd ~/isaac_ws/legged-training

# PPO plumbing check: 32 parallel robots, 10 iterations.
legged-train train --experiment static_residual_flat \
  --num-envs 32 --max-iterations 10 --headless

# Or begin a longer run once tracking/reward diagnostics are satisfactory:
# legged-train train --experiment static_residual_flat \
#   --num-envs 32 --max-iterations 1000 --headless

# Choose the exact run saved by training:
RUN="outputs/static_residual_flat_YYYYMMDDTHHMMSSZ"

# Compare RL residual policy against nominal-only Static on the same snapshot:
legged-train evaluate --run "$RUN" --checkpoint latest --episodes 32 --headless
legged-train evaluate --run "$RUN" --nominal-only --episodes 32 --headless

# Continue a run for additional PPO iterations:
legged-train resume --run "$RUN" --checkpoint latest \
  --max-iterations 200 --headless

# Start a new run from existing weights without restoring optimizer state:
legged-train finetune --experiment static_residual_flat \
  --from-run "$RUN" --max-iterations 200 --headless

# Optional ONNX export dependency set (not installed by setup script):
python -m pip install -e '.[export]'
legged-train export --run "$RUN" --checkpoint latest --format onnx
```

`RUN` is a placeholder: substitute an actual folder printed by the
`train` command, or list runs using `ls -td outputs/static_residual_flat_*/`.
Trained checkpoints are saved even at the end of a short 10-iteration run.
A run includes frozen YAML snapshots, versions, Git SHAs and its
observation contract; `resume` does **not** automatically pick up later
changes to the default experiment YAML. Headless evaluation does not
require an X server or open a window.

### 5. Graphical play and keyboard teleoperation (one robot)

The default `play` command is **policy playback**, not teleoperation.
Use `--teleop keyboard` to override the scenario's random commands with
manual body-frame **(vx, vy, wz)** references. The trained joint-residual
policy is optional; the nominal C++ Static controller remains unchanged.
The teleop loop does not change the training or evaluation command source.

**Recommended first test: nominal Static, no RL residual.**

```bash
conda activate isaaclab
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd ~/isaac_ws/legged-training
RUN=$(ls -td outputs/static_residual_flat_*/ | while read -r run; do
  [[ -f "${run}/model_9.pt" ]] && { echo "$run"; break; }
done)

# If running on imperial with a real desktop session/monitor:
legged-train play --run "$RUN" --nominal-only --teleop keyboard

# Apply the policy saved by PPO *in addition* to Static:
legged-train play --run "$RUN" --checkpoint latest --teleop keyboard
```

`RUN` must point to a **training run** that contains `model_*.pt`;
the nominal-only path also accepts any valid run snapshot. A convenient
alternative is to set `RUN=outputs/<your-actual-training-run>`.
Teleoperation runs **one environment**, with a one-hour simulation-time
episode timeout (automatic fall/tilt/controller-failure resets are retained).
The camera initially follows the robot's articulation root.

**Controls** (click/focus the Isaac viewport or the streamed client first):

| Key | Command |
| --- | --- |
| **↑ / ↓** (or NumPad 8/2) | Forward / reverse (body X) |
| **← / →** (or NumPad 4/6) | Left / right (body Y, positive left) |
| **Z / X** (or NumPad 7/9) | Yaw counterclockwise / clockwise |
| **L** | Zero all motion commands |
| **R** | Reset robot and zero motion |
| **K** | Quit teleoperation |
| **Ctrl+C** in launching terminal | Exit |

The keyboard is Isaac Lab's native `Se2Keyboard`. Pressing a movement key
sets the corresponding command only **while it is held**; release returns
that axis to zero. Nominal key speeds are clamped to this run's scenario:
`vx=±0.15 m/s`, `vy=±0.08 m/s`, `wz=±0.25 rad/s`.
The C++ motion-command filter still applies its normal rate limits.
The loop prints measured/commanded twist telemetry every 50 steps,
approximately once per simulated second.

#### Remote desktop via SSH: WebRTC livestream (recommended)

An SSH terminal alone **does not display a graphical viewport**. On
`imperial`, enable **private-network streaming** using Isaac Lab 2.3.x
`AppLauncher`:

```bash
# Run on imperial over SSH (not on the laptop):
conda activate isaaclab
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"
cd ~/isaac_ws/legged-training
RUN=outputs/static_residual_flat_20261123T094849Z

LIVESTREAM=2 ENABLE_CAMERAS=1 legged-train play \
  --run "$RUN" --nominal-only --teleop keyboard
```

On the **laptop**, install/open the official
[Isaac Sim WebRTC Streaming Client](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/manual_livestream_clients.html).
Connect to **imperial's LAN/VPN IP** (not `127.0.0.1`).
In a trusted private network, the host must allow **TCP 49100** (signaling)
and **UDP 47998** (stream), and the client must be able to reach both.
The streamed viewport delivers keyboard input to the running simulation.
Only one client can connect to each Isaac Sim instance.

NVIDIA streaming endpoints should not be exposed openly to the public
Internet; use a trusted LAN/VPN and appropriate firewall rules.
Ordinary SSH port forwarding is insufficient for WebRTC media over UDP.
This workflow has been integrated against the Isaac Lab 2.3.2 APIs but
**requires an end-to-end graphical/WebRTC test on your workstation**.

If a local display is available but you launched a shell via SSH,
use a local terminal in that desktop session, not bare SSH without
`DISPLAY`. For local GUI play do not set `HEADLESS=1`, `LIVESTREAM=2`,
or `--headless`. For remote play, use the streaming command above.

### Validation status (2026-11-23)

Validated on `imperial` (Ubuntu 22.04, RTX 4070) using Conda `isaaclab`
(Python 3.11.17, Isaac Sim 5.1.0, torch 2.7.0+cu128, NumPy 1.26,
RSL-RL 3.0.1):

- Native binding `legged_runtime.BatchControlPipeline` imports and passes
  parity tests, including zero residual vs the C++ Static baseline.
- `smoke --num-envs 4 --steps 300`: 0 invalid controller steps,
  0 terminations over 6 simulated seconds.
- Nominal-only evaluation: 4/4 full 15-second episodes, 0 falls;
  RMS tilt ≈ 0.022 rad and mean height error ≈ 0.005 m.
  Velocity tracking is **not yet validated as accurate**,
  especially yaw (`wz` mean absolute error ≈ 0.201 rad/s).
- PPO: 32 environments × 10 iterations completed (7,680 transitions)
  and a checkpoint was written. This verifies the complete training
  pipeline but **does not establish policy convergence or improvement
  relative to Static**.

### Troubleshooting

- `MJCFCreateImportConfig wasn't registered`: the repo enables the
  `isaacsim.asset.importer.mjcf` extension automatically when converting;
  ensure this repo is up to date and use Isaac Sim 5.1.
- `Multiple articulation roots`: `configs/robots/illustrative.yaml`
  explicitly selects `/base_link/base_link`. Do not remove the
  physical quadruped or its mass/inertia from the USD.
- `Contact reporter API not found`: the environment attaches separate
  PhysX reporters to nested rigid foot bodies before cloning environments.
  Re-run with `LEGGED_DEBUG_STARTUP=1` to inspect foot paths.
- `Missing liburdfdom / yaml-cpp / CMake`: run
  `bash scripts/install.sh --with-apt` or install the system packages
  from step 1.
- `No module named legged_runtime`: reactivate the **same Conda env**
  used to build it and rerun `bash scripts/install.sh --skip-clone`.
- `Kit logs but no Python traceback`: run with
  `PYTHONFAULTHANDLER=1 LEGGED_DEBUG_STARTUP=1` and inspect the
  JSON result; Isaac Sim shutdown can mask a nonzero process exit code.
- SSH with no desktop is supported: `smoke`, `train` and `evaluate`
  use headless Kit; graphical `play` is not required.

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

- **First GPU smoke/evaluation and PPO plumbing run succeeded on 2026-11-23**; longer training, reproducibility across machines, command tracking and sim-to-real deployment remain unvalidated.
- The first prototype supports only illustrative quadruped, flat ground, PPO, Static and positional residuals; plugins for Kinematic/MPC, recovery, multiple terrains and Soberano_v0 are future work.
- The C++ pybind exposes final joint commands but not unmodified nominal q_ref, swing phases, nominal contact modes or diagnostics; these are not silently reconstructed in Python.
- The first policy assumes measured base velocity/contacts are available. Future deployment must provide compatible estimators and apply observation noise/randomization for sim-to-real.
- The first environment enables individual PhysX contact reporters on nested MJCF-imported rigid foot bodies and checks 12 actuated joints against the URDF and semantic foot names. It **fails early** when model/contact frame names do not match.
- The explicit torque effort mapping and contact-sensor foot indexing must be validated against the specific Isaac Lab version before claiming sim-to-sim equivalence.
- Resume restores model/optimizer state through RSL-RL; fine-tuning starts a new run from actor/critic weights without restoring its optimizer. Exact physics RNG state is not currently serialized.
- The new project has no effect on `legged-ros2`, the physical motors or Pedro's development branches.

Official documentation: https://isaac-sim.github.io/IsaacLab/v2.3.2/source/tutorials/03_envs/create_direct_rl_env.html
