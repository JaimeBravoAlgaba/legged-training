# legged-training

An **external Isaac Lab 2.3.x project** for training joint-position **Residual RL over the real C++ locomotion stack**. First experiment: `static_residual_flat` (12 residual joint offsets, Static force feedforward, PPO with RSL-RL). No gait/IK/Static reimplementation in Python.

> Status: **GPU integration validated (2026-11-23)** on Isaac Sim 5.1 / Isaac Lab 2.3.2: C++ Static smoke, nominal evaluation and a 32-environment 10-iteration PPO training run succeeded. This is not proof of converged policy performance or sim-to-real safety; do not deploy a learned policy to physical hardware without separate validation.

## Architecture

```text
Isaac Lab scene (robot state, contacts, terrain)
  -> [canonical name mapping + CPU NumPy] -> legged_runtime.BatchControlPipeline
  -> C++ Gait + Footholds + Swing + IK + Static(-JᵀF)
  -> JointReferenceMux -> C++ ResidualMixer(q_nom + delta_q, dq_nom + delta_dq)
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

## Legged Training Studio (NiceGUI, V2)

Studio is an optional browser-based control panel for Isaac Lab experiments,
inspired visually by LM Studio. **It runs in a separate, light Python virtual
environment and does not import Isaac Sim**. The existing `legged-train` CLI
and robot C++ libraries remain the execution backend.

### One-time installation on Imperial

```bash
cd ~/isaac_ws/legged-training
git pull --ff-only

# This does not modify CUDA, drivers, Conda or your installed Isaac Lab.
bash scripts/studio/bootstrap.sh

# Starts a browser application on localhost:8080.
bash scripts/studio/start.sh
```

Open **http://127.0.0.1:8080** on Imperial. You can alternatively start
the UI with `./.venv-studio/bin/legged-train ui` or
`./.venv-studio/bin/legged-studio` after installing the Studio extra.

To bind Studio to a specific local or VPN interface and port:

```bash
bash scripts/studio/start.sh --host 10.0.0.12 --port 8081
```

Open `http://10.0.0.12:8081` from a reachable client. The address must be
assigned to the Studio host. Both options are optional; the default bind
address is `127.0.0.1` and the default port is `8080` (or `STUDIO_PORT`).
Studio has no multi-user authentication; use a trusted network or VPN.

Access from your laptop through SSH, without publicly exposing the UI:

```bash
ssh -L 8080:127.0.0.1:8080 jaime@imperial
```

Then open `http://127.0.0.1:8080` on the laptop.

### Studio V2 navigation

- **Robots, Controllers, Environments:** direct YAML editor with syntax validation, file creation/duplication/deletion, external-change detection and unsaved file-switch confirmation.
- **Experiments:** select YAML components and launch jobs; optional launch overrides are explicit. Experiment and agent YAMLs use the same editor. Validation uses a disposable snapshot.
- **Runs:** unified jobs/history, live TensorBoard scalar graphs, run comparison, YAML differences, console search/pause/scroll/download, checkpoint selection, evaluation, resume, play and export. Older snapshots are discoverable even if the job/run association was not recorded.
- **Git:** stage/unstage selected files, commit, push and fast-forward pull.
- **System:** interpreter setup, diagnostics, installation and maintenance.

Studio reads RSL-RL event files locally; no separate TensorBoard server is required.
New training runs publish an explicit job-to-output link and record reward,
locomotion and effort-target metrics. Hardware metrics refer to the whole
machine and are live only. Resume merges scalar points by step, preferring
the latest event for duplicate steps. Long plots use bounded scalar sampling,
so CSV export represents the displayed sample, not the complete raw history.
Existing raw event files and full console logs remain on disk.

After pulling V2, rerun `bash scripts/studio/bootstrap.sh` to install the
additional optional Studio dependencies (TensorBoard, psutil, NVML).
Restart Studio with `bash scripts/studio/start.sh`. Existing running jobs
should not be stopped merely by restarting the browser or Studio.
Real Isaac/GPU and interactive browser validation are required on Imperial.

### Standalone installation and maintenance scripts

Use `bash scripts/studio/bootstrap.sh` to install the UI and
`bash scripts/studio/start.sh` to run it. All install/maintenance scripts
accept `--help` and expose restricted, repeatable terminal operations:

```bash
bash scripts/environment/verify.sh --json
bash scripts/environment/rebuild_runtime.sh --dry-run
bash scripts/environment/rebuild_runtime.sh
bash scripts/environment/install.sh --dry-run
```

`install.sh` wraps the existing native installer and **requires Isaac Sim
5.1 + Isaac Lab 2.3 to be present already in Conda**. This first version does
not provision those large NVIDIA prerequisites or change GPU drivers from the
browser. Install/rebuild actions require explicit confirmation and are logged
as jobs. The UI is never allowed to accept arbitrary shell commands.

### Live runs and safety

Studio launches the existing Python CLI using the selected Isaac Lab Conda
interpreter, without running Kit in the NiceGUI server. It will not start
another heavy job while an active or starting GPU job is registered. Interactive
`play` runs use nominal teleoperation; select WebRTC if you are connected
remotely. The Isaac Sim viewport itself is **not embedded** in Studio.

The current actor/adapter still expects **four feet and 12 revolute joints**.
Only the illustrative quadruped has previously been tested interactively on
Imperial; Soberano's source-derived URDF-to-USD integration must be checked
with a physical smoke test before depending on its locomotion.

The generated YAML snapshots, output logs and Studio state are ignored by Git;
you can commit intentional changes to `configs/` and source files from the Git
page. Source YAML files are never silently overwritten when launching a
temporary experiment. Stage and commit actions remain distinct from Save.

### Structure

```text
src/legged_training/studio/
├── main.py               # NiceGUI entrypoint
├── cli.py                # JSON terminal API
├── config_store.py       # YAML catalog, safe paths, round-trip edit
├── experiment_builder.py # immutable YAML job specifications
├── environment.py        # installation and interpreter diagnosis
├── git_service.py        # allowlisted Git operations
├── jobs.py               # persistent jobs
├── worker.py             # detached child process / exit status
└── ui/                   # multipage LM Studio-inspired browser views
scripts/studio/            # bootstrap and launch
scripts/environment/       # install, verify, rebuild
```

### Known limitations and next validation

CI runs offline tests and a NiceGUI HTTP route smoke; it cannot launch Isaac
Sim/PhysX or verify actual GUI rendering on Imperial. Studio's first release
does not support an embedded 3D viewer, multi-user authentication, arbitrary
model topology, automatic OS/NVIDIA setup, or all proposed V2 monitoring features. Use the direct YAML editor and existing CLI for unsupported options. The Studio server binds to
localhost by default; do not expose it directly to untrusted networks.

---

## Multi-robot: Illustrative / Soberano (2026-11-23)

The command-line interface supports selecting **robot, nominal C++ locomotion
mode and controller YAML** without creating/training a PPO checkpoint. The
physical Soberano integration is new; its source-derived inertials and collision
shapes are implemented but **Soberano URDF→USD and physical gait are not yet
GPU-validated**. The earlier Illustrative MJCF workflow is unchanged.

### Nominal interactive GUI, no trained policy needed

```bash
conda activate isaaclab
cd ~/isaac_ws/legged-training
git pull --ff-only
export LEGGED_SRC="$HOME/isaac_ws/legged_ws/src"

# Already validated: illustrative with Static feedforward.
legged-train play --experiment static_residual_flat \
  --robot illustrative --controller static --nominal-only --teleop keyboard

# Disable static force feedforward; keep IK, gait and joint PD.
legged-train play --experiment static_residual_flat \
  --robot illustrative --controller kinematic --nominal-only --teleop keyboard
```

For Soberano, use the canonical exported `soberano_v0` URDF shared with ROS2:

```bash
# Inspect effective experiment and native controller selection *offline*.
python - <<'PY'
from legged_training.settings import load_experiment
cfg = load_experiment("static_residual_flat", robot="soberano", controller="static")
print("Robot YAML:", cfg["_paths"]["robot"])
print("Controller:", cfg["_paths"]["runtime"])
print("Model format:", cfg["_robot"]["asset_format"])
PY

# First convert the physical URDF to USD (caches the result).
legged-train assets --experiment soberano_static_residual

# Check first without a viewport. Do not train PPO until this passes.
legged-train smoke --experiment soberano_static_residual --num-envs 1 --steps 100

# Only after a successful smoke test:
legged-train play --experiment soberano_static_residual \
  --nominal-only --teleop keyboard

# Alternate mode, still with the same Soberano model:
legged-train play --experiment static_residual_flat \
  --robot soberano --controller kinematic --nominal-only --teleop keyboard
```

New Soberano experiments use `legged-robot-description-cpp/robots/soberano/urdf/soberano_v0.urdf`
directly for both physics import and C++ IK. Xacro expansion remains available
for older snapshots and custom robot descriptions. No ROS 2 runtime or DAE mesh
download is required for the collision proxy.

**Soberano physics:** Isaac Lab imports the generated canonical URDF via its
native `UrdfConverter` (no fabricated MJCF). All link masses, inertia tensors,
joints and primitive collision shapes are preserved. The original per-link masses
sum to **15.300816 kg** (asset preparation verifies this against the
`stance_controller.mass_kg` YAML value). The model declares 0.022 m feet and
hip/thigh effort limits of 23.7 Nm (calf 45.43 Nm), so the simulation still
conservatively caps **all 12 actuators at 23.7 Nm**. New experiments start from
STAND (hip 0, thigh 0.9, calf -1.5 rad) at 0.333 m above the floor; the batch
runtime uses 0.311 m above the foot centres with ground_z_O=0.022 m.
The measured hardware mass (13.177 kg) is distinct from the simulated model mass.
The URDF import does not reproduce MJCF-specific joint damping, armature or
frictionloss. Existing checkpoints retain their original YAML snapshots and
must be validated against the model revision before reuse. The root is free-floating and imported joint drives are disabled to
avoid double-applying PD gains; the existing C++ HybridPD → effort pipeline
continues to own all joint control.

The original Soberano COLLADA visual meshes are not shipped with the training
project. The `collision_proxy` visual mode reuses the **original collision
primitives** as simplified visuals; it does not change any collision, inertial
or joint data. Importing and retaining original DAE meshes for higher visual
fidelity is future work. Initial joint configuration and locomotion gains are
**starting hypotheses, not validated Soberano dynamics**.

| Robot YAML | Controller YAML | Nominal mode | Source |
| --- | --- | --- | --- |
| `illustrative.yaml` | `static.yaml` | static | Physics MJCF + URDF IK |
| `illustrative.yaml` | `kinematic.yaml` | kinematic | Same physical MJCF |
| `soberano.yaml` | `soberano_static.yaml` | static | Canonical soberano_v0 URDF |
| `soberano.yaml` | `soberano_kinematic.yaml` | kinematic | Same physical URDF |

### Selecting a YAML file explicitly

You can pass `--controller-config configs/controllers/custom.yaml` alongside
`--robot` and `--controller`. The native `locomotion.control_mode` **must
match** the CLI `--controller`; the loader rejects contradictory settings.
The robot-specific controller is chosen automatically for known robot/mode pairs.
For example:

```bash
cp configs/controllers/soberano_static.yaml configs/controllers/soberano_static_test.yaml
# Edit controller gains, gait period/duty or touchdown in *_test.yaml.
legged-train play --experiment soberano_static_residual \
  --controller static \
  --controller-config configs/controllers/soberano_static_test.yaml \
  --nominal-only --teleop keyboard
```

The same flags are supported by `assets`, `smoke`, `train` and `finetune`.
To start new PPO training with an explicitly selected robot/controller:

```bash
# Only after Soberano can walk stably with nominal Static.
legged-train train --experiment soberano_static_residual \
  --num-envs 32 --max-iterations 10 --headless
```

Each new train/smoke/live nominal-play run gets its own immutable configuration
snapshot under `outputs/`; a live nominal play session no longer needs
`--run`. Existing trained policy playback remains unchanged:

```bash
legged-train play --run outputs/static_residual_flat_YYYYMMDDTHHMMSSZ \
  --checkpoint latest --teleop keyboard
```

The `--run` mode deliberately **rejects robot/controller overrides**: a
checkpoint trained for one robot must never be silently replayed on another.
To tune a controller, launch a fresh nominal `--experiment` instead.
`legged-train list` prints the currently available experiment profiles.

**Current constraints:** only a four-limbed, 12-DOF robot with
`*_hip_joint`, `*_thigh_joint`, `*_calf_joint` and four semantic feet is
supported by the residual actor and native adapter. Robot URDF and USD joint names
must agree, with the same physical kinematics/frames. Soberano's URDF importer
may require root/frame mapping adjustments after the first on-GPU smoke.
A Go2-specific physical model and configuration have **not** been added yet.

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

The first experiment uses `physics_hz=200`, `locomotion_hz=50`, `controller_hz=200`, `residual_hz=50`, action scales 0.05 rad and 0.50 rad/s. The Python bridge converts GPU tensors to CPU NumPy; **this incurs synchronization and may become expensive at high env counts**. Measure throughput before increasing `num_envs`.

## Data contracts and comparison

Current actor observation order (`observation_contract.json`, 80 scalars):

- Base linear/angular velocity, projected gravity and height (10).
- Joint position offsets, measured joint velocities, measured contacts (28).
- Commanded velocity, height and orientation (6).
- Gait phase sine/cosine and nominal contacts (12).
- Previous normalized residual actions (24).

The actor outputs 24 normalized actions (clipped to [-1,1] before scaling),
first 12 position offsets in canonical joint order, next 12 velocity offsets
in the same order. The **C++ ResidualMixer** bounds and fades both; torque
is computed once as `kp*(q_ref-q)+kd*(dq_ref-dq)+tau_ff` and applied to zero-gain
Isaac effort actuators. Historical run snapshots retain their 52/68-input,
12-output contracts; they are not new catalog entries.

`--nominal-only` evaluates the same Static environment with zero residual action. Compare seeds, command distributions and episode lengths when reporting results. Export manifests include input/output contracts and action scales; ONNX export checks PyTorch/ONNX Runtime numerical parity.

## Limitations and next steps

- **First GPU smoke/evaluation and PPO plumbing run succeeded on 2026-11-23**; longer training, reproducibility across machines, command tracking and sim-to-real deployment remain unvalidated.
- The first GPU-validated prototype supports the illustrative quadruped on flat ground with Static and positional residual PPO. Nominal kinematic mode and a physical Soberano Xacro→URDF importer are implemented but not yet physically validated on GPU; MPC, recovery, additional terrains and Go2 remain future work.
- The C++ pybind exposes final joint commands, gait phase and nominal contacts, but not unmodified nominal references or detailed joint diagnostics.
- The first policy assumes measured base velocity/contacts are available. Future deployment must provide compatible estimators and apply observation noise/randomization for sim-to-real.
- The first environment enables individual PhysX contact reporters on nested MJCF-imported rigid foot bodies and checks 12 actuated joints against the URDF and semantic foot names. It **fails early** when model/contact frame names do not match.
- The explicit torque effort mapping and contact-sensor foot indexing must be validated against the specific Isaac Lab version before claiming sim-to-sim equivalence.
- Resume restores model/optimizer state through RSL-RL; fine-tuning starts a new run from actor/critic weights without restoring its optimizer. Exact physics RNG state is not currently serialized.
- The new project has no effect on `legged-ros2`, the physical motors or Pedro's development branches.

Official documentation: https://isaac-sim.github.io/IsaacLab/v2.3.2/source/tutorials/03_envs/create_direct_rl_env.html


### Current Soberano residual policy

Select `soberano_static_residual` in Studio. This is the canonical q/dq residual
experiment with mixed commands, zero-mean actor initialization and RSL-RL
observation normalization. Rebuild the native Python bindings to use the
`residual_dq` channel. Before the first scheduler tick after reset, phase is
zero and nominal contacts are stance. The physical termination penalty is
not multiplied by dt; controller failures are logged separately.
Start with a smoke test and short diagnostic training before a long run.

### Mixed commands and configurable Runs workspace

Select `soberano_static_residual` (scenario `flat_ground_mixed`)
for a fresh controlled experiment. The uniform scenario remains available as a command-distribution option.
The mixed scenario samples 40% combined, 20% longitudinal, 15% lateral,
15% rotation, 10% stand, independently per environment at reset/resampling.
Only active axes are sampled from their original ranges. A resumed old run retains its frozen scenario and policy contract.

In Runs, drag panel headers toward any panel edge to split that region, or toward
the workspace border to dock at the root. Dropping in a panel center swaps them.
Drag the separators with the mouse to resize either axis; ratios are saved and
recalculated against the available viewport. Add independent metric panels, each with its own selections,
x-axis, smoothing and log scale. Layout and additional panel count persist in the
browser. Export CSV complete includes all stored scalar tags and points for the
selected run and comparisons, without plot smoothing or the 5000-point display cap.
Duplicate iterations are resolved to the latest wall time as in the monitor.

New Studio jobs supervise Isaac's isolated process group. Stop requests SIGINT,
then escalates to TERM/KILL if necessary, and only reports cancellation once the
group exits. Normal shutdown has a watchdog. This preserves existing checkpoints,
but is not a guarantee of a new checkpoint on stop. Already running legacy
workers do not acquire the new supervisor; restart them after updating.


Each metric chart has its own compact draggable header. Drag onto another
chart inside the same panel to change their order, or use the width icon to
span the full row. The chart layout adapts to the panel width and persists
locally. Run legends are shared per panel (only for comparisons), and the
complete run name is available in hover information rather than consuming
plot area.


### Visual experiment workspace

Experiments has its own resizable docking layout: catalog, component
selectors, categorized parameters, derived summary and YAML draft editor.
Visual edits update the YAML draft, and manual YAML edits are applied using
Apply YAML before validation or launch. Component selections are managed
in the component panel. Launch creates a frozen snapshot without editing
catalog files. Save explicitly confirms shared catalog changes; Save As
copies modified components to separate YAMLs (logical robot/scenario names
are unchanged), and shares unchanged components. Rename/delete affects only
the experiment selector, not shared component files or previous runs.
Fine-tuning creates a new run from a compatible checkpoint without restoring
the old optimizer; Resume in Runs still uses the original frozen configuration.


### Current residual policy

The active Soberano experiment is `soberano_static_residual`: 24 normalized actions
(first 12 position offsets, next 12 velocity offsets), 80 observations including
all previous actions. Scale q=0.05 rad, dq=0.50 rad/s, native limits 0.1 rad and
1 rad/s. Velocity magnitude cost uses normalized actions; rate cost uses the
physical change in velocity offset divided by policy dt (rad/s²). No torque residual.
Old 12-action snapshots retain their original contracts for playback/export/resume;
no cross-contract fine-tuning. Rebuild the native Python binding after updating.

### Run names and checkpoint maintenance

New runs display `robot_YYYY-MM-DD` (UTC) by default. Set a custom name in
Experiments or rename a saved run via the pencil in the fixed Runs header.
Display names are stored in `studio_name.json`; paths, snapshots and CSV run IDs
remain stable. New directories use the robot and a unique UTC timestamp.
Use **Gestionar checkpoints** to select specific weights or all older weights
while keeping the newest. Confirm permanent deletion after inspecting the
estimated reclaimed size. Metrics, evaluations, configs and ONNX exports are
untouched. Stop Studio jobs before deleting; updated CLI runs also hold an
exclusive lock during training, play, evaluation and export.


### Studio workspace responsibilities

- **Experimentos**: reusable training recipes; edit, validate, save, duplicate,
  compare and launch PPO from scratch or by fine-tuning. The training dialog
  owns the run name and source checkpoint; a new run snapshots the actual
  draft whether or not the user saves the recipe.
- **Ejecuciones**: one entry per training run, read-only frozen configuration,
  plots, console, checkpoints, resume, ONNX export, completed evaluations,
  delete and restore a recipe. Resume from the latest retained checkpoint;
  use fine-tuning to fork from an earlier one.
- **Simulación**: nominal live resources or a frozen training run with/without
  PPO. Play with keyboard/WebRTC, evaluate, smoke test and prepare USD.
  Standalone simulation sessions live in `outputs/simulations/`; evaluation
  of an existing training run remains in its evaluations folder. The page
  has its own supervised job history and console. Old ambiguous CLI sessions
  may still appear in Runs; no existing directories are migrated.
- **Recursos**: shared robot, controller, scenario and PPO agent catalogs.
  Saving a recipe uses deterministic private component aliases for changed
  resources; explicitly check the shared update option to modify the library.
  Duplicating a recipe copies its private components. Deleting a recipe
  removes only its unreferenced owned components, not training results.
- **Desarrollo**: Git and system setup/maintenance (with its own job history).

The existing CLI remains valid. A standalone nominal evaluation can now run
without a trained checkpoint:
```bash
legged-train evaluate --experiment soberano_static_residual --nominal-only --episodes 32 --headless
```


### Recipe workspace

Experiments are now independent dockable recipe panels. Open several saved
recipes or duplicate a draft; edit its name directly in the header. The four
ingredient selectors link to their dedicated resource editors. Training
parameters remain local, and advanced options are collapsed initially. The
recipe YAML is available from the panel menu. The comparison switch highlights
differences against the first open recipe. Saving or opening the training dialog
automatically validates the recipe; there is no redundant Validate button.
Training a draft preserves the other open recipes; the panel provides a link to
the new run. Saved open recipes and dock arrangements are remembered in the
browser; unsaved edits are session-local and protected by an unload warning.

### Checkpoint comparison in Runs

Select the run in the fixed header and compare training metrics via the toolbar.
The default dock has three panels (Checkpoints, Metrics, Console). Select weights
in the checkpoint list for permanent deletion or sequential headless evaluation.
Each batch can include a nominal baseline and uses the frozen configuration and
seed. Parallel environments can exceed the requested episode count; policies
with different terminations can receive different subsequent commands. Results
are tagged by comparison ID in the run's evaluations directory. The worker stops
at the first failed evaluation and keeps completed results. Interactive play
remains in Simulation; resume, export, fine-tune and snapshot actions are in
context menus.

### Robot 3D preview (Studio)
Run `bash scripts/studio/bootstrap.sh` once after upgrading, then
`bash scripts/studio/start.sh`. Bootstrap installs Xacro and pinned Three.js
(0.164.1) and URDF Loader (0.12.6) into the local Studio cache. Internet is
needed only for installation; viewing uses local browser WebGL, not Isaac.
The Robots page resolves the saved URDF or canonical Xacro via LEGGED_SRC
(default: ../legged_ws/src). Soberano's original DAE files belong in
legged-robot-description-cpp/robots/soberano/meshes. Missing meshes use
available collision primitives and are reported in the viewer. Visual,
collision and overlay views are independent of the training visual_mode.
For URDF packages outside the canonical Xacro package convention, define
`mesh_packages: {package_name: relative/package/path}` in the robot YAML.
Optional `preview_joint_angles` maps explicit joint names to initial positions
for robots not using the hip/thigh/calf naming convention. No robot commands,
posture editing or physics simulation are performed.

## Offline timing profiles

After updating, run `bash scripts/studio/bootstrap.sh` and `bash scripts/studio/start.sh`.
Open **Robots → select robot → Timing** to enter a server-side rosbag path or upload a `.zip`, `.db3` or `.mcap`. Profiles are associated automatically with the selected robot; unassigned legacy profiles can be explicitly associated. The interactive pipeline shows execution durations and input ages (not transport latency), with statistics or a selected cycle synchronized to its Gantt chart. Missing measurements show N/D. The old `/timing` URL redirects to Robots. Timing uses three movable panels (pipeline, timeline, metrics). Drag either handle of the global time range or enter exact start/end seconds; the analysis updates on release or confirmation. Import from the toolbar, select a profile to open it, and save a new profile with a name. Edits to a saved interval can be stored as a copy; original samples remain intact. Unsaved analysis is page-local and navigation prompts before discarding it.
For split bags, use the directory with `metadata.yaml` or ZIP the entire directory.
Select an interval, optionally specify the target frequency (e.g. 100 Hz), and save a profile.
Only `/debug/timing` is read; no ROS 2 installation or live subscription is required.

```bash
.venv-studio/bin/legged-train timing inspect /path/to/bag --target-hz 100
.venv-studio/bin/legged-train timing import /path/to/bag --name soberano_walk --robot soberano --start 2 --target-hz 100
.venv-studio/bin/legged-train timing list
.venv-studio/bin/legged-train timing report soberano_walk
.venv-studio/bin/legged-train timing export soberano_walk --output timing.csv
```

Profiles in `configs/timing/` pair YAML metadata with local compressed NPZ samples (not tracked by Git).
Copy both files to another machine. Original bags are not copied. The source clock is used for update intervals, while bag receipt timestamps are used for interval selection and received rate. Timing is host-side only; nested durations are not additive. This does not inject delays into training.
