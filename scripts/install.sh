#!/usr/bin/env bash
# Install legged-training and its native C++ binding into an existing
# Isaac Lab / Isaac Sim Conda environment. No ROS or physical motors.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "\${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="\${ISAAC_WS:-$(dirname -- "$ROOT_DIR")}"
LEGGED_SRC="\${LEGGED_SRC:-\${WORKSPACE}/legged_ws/src}"
CONDA_ENV_NAME="\${ISAAC_CONDA_ENV:-isaaclab}"
GIT_BASE="\${LEGGED_GIT_BASE:-git@github.com:JaimeBravoAlgaba}"
WITH_APT=false
SKIP_CLONE=false
SKIP_TESTS=false
SMOKE=false

usage() {
  cat <<'HELP'
Install legged-training into an already activated Isaac Lab Conda environment.

Usage: bash scripts/install.sh [--with-apt] [--skip-clone] [--skip-tests] [--smoke]

Prerequisites: Linux, NVIDIA driver, Isaac Sim 5.1, Isaac Lab 2.3.x,
Python 3.11 Conda environment (default name: isaaclab). See README.md.

  --with-apt    Install Ubuntu C++ dependencies using sudo apt-get.
  --skip-clone  Use existing sibling C++ Git clones; fail if any is missing.
  --skip-tests  Skip unittest suite (doctor still runs).
  --smoke       Run one-environment, one-step headless Isaac Sim smoke test.
  -h, --help    Show this help.

Environment variables:
  ISAAC_WS         Workspace (default: parent directory of legged-training).
  LEGGED_SRC       C++ checkout root (default: $ISAAC_WS/legged_ws/src).
  ISAAC_CONDA_ENV  Expected Conda env name (default: isaaclab).
  LEGGED_GIT_BASE  Git remote base (default: git@github.com:JaimeBravoAlgaba).
                   For HTTPS: https://github.com/JaimeBravoAlgaba

Existing clones are never reset or git-pulled. This script pins RSL-RL 3.0.1
(the tested API) without changing Isaac Sim, Isaac Lab, PyTorch or CUDA.
HELP
}

say() { printf '\n[legged-training setup] %s\n' "$*"; }
die() { printf '\n[legged-training setup] ERROR: %s\n' "$*" >&2; exit 1; }

while (( $# )); do
  case "$1" in
    --with-apt) WITH_APT=true ;;
    --skip-clone) SKIP_CLONE=true ;;
    --skip-tests) SKIP_TESTS=true ;;
    --smoke) SMOKE=true ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "Unknown option: $1" ;;
  esac
  shift
done

[[ "$(uname -s)" == Linux ]] || die "This installer targets Linux."
command -v python >/dev/null || die "python not found; activate Conda first."
command -v git >/dev/null || die "git not found. Install git first."
[[ -n "\${CONDA_PREFIX:-}" ]] || die "Activate Conda: conda activate \${CONDA_ENV_NAME}"
[[ "\${CONDA_DEFAULT_ENV:-}" == "$CONDA_ENV_NAME" ]] || \
  die "Expected Conda environment '$CONDA_ENV_NAME' (active: '\${CONDA_DEFAULT_ENV:-none}'). Set ISAAC_CONDA_ENV if needed."
export LEGGED_SRC

# Check package availability without importing the simulator before AppLauncher.
python - <<'PY'
import importlib.metadata as metadata
import importlib.util
import os
import pathlib
import sys
conda_prefix = pathlib.Path(os.environ["CONDA_PREFIX"]).resolve()
python_prefix = pathlib.Path(sys.prefix).resolve()
if conda_prefix != python_prefix:
    raise SystemExit(f"Python is not from active Conda env: {sys.executable}")
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Isaac Sim 5.1 requires Python 3.11.")
required = {
    "isaacsim": "Isaac Sim", "isaaclab": "Isaac Lab",
    "isaaclab_rl": "Isaac Lab RL bridge", "torch": "PyTorch",
    "numpy": "NumPy", "yaml": "PyYAML",
}
missing = [label for module, label in required.items() if importlib.util.find_spec(module) is None]
if missing:
    raise SystemExit("Missing in Conda env: " + ", ".join(missing) +
                     ". Install Isaac Sim 5.1 + Isaac Lab 2.3.x first (README).")
for distribution in ("isaacsim", "isaaclab", "torch", "numpy", "rsl-rl-lib"):
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        version = "not installed"
    print(f"  {distribution}: {version}")
try:
    version = metadata.version("isaacsim")
    if not version.startswith("5.1."):
        print(f"  WARNING: validated Isaac Sim 5.1; found {version}")
except metadata.PackageNotFoundError:
    print("  WARNING: Isaac Sim distribution version unknown")
print("  NOTE: Isaac Lab 2.3.x source checkout can report a different package"
      " version (e.g., 0.48.0) in importlib.metadata.")
PY

if "$WITH_APT"; then
  say "Installing Ubuntu C++ dependencies (sudo may prompt)"
  command -v apt-get >/dev/null || die "--with-apt requires apt-get"
  if [[ "$(id -u)" == 0 ]]; then
    apt-get update
    apt-get install -y git build-essential cmake pkg-config liburdfdom-dev libyaml-cpp-dev
  else
    command -v sudo >/dev/null || die "sudo missing; install build dependencies manually"
    sudo apt-get update
    sudo apt-get install -y git build-essential cmake pkg-config liburdfdom-dev libyaml-cpp-dev
  fi
fi
for tool in cmake c++ pkg-config; do
  command -v "$tool" >/dev/null || die "Missing $tool; install build-essential cmake pkg-config liburdfdom-dev libyaml-cpp-dev"
done
pkg-config --exists urdfdom || die "Missing urdfdom headers; sudo apt install liburdfdom-dev"
if ! ldconfig -p 2>/dev/null | grep -q 'libyaml-cpp'; then
  say "WARNING: yaml-cpp not in system linker cache. If CMake fails: sudo apt install libyaml-cpp-dev"
fi

repos=(
  legged-robot-description-cpp
  leg-kinematics-cpp
  legged-reference-generator-cpp
  legged-state-estimator-cpp
  legged-locomotion-cpp
  legged-joint-controller-cpp
  legged-platform-cpp
  legged-runtime-cpp
)
mkdir -p -- "$LEGGED_SRC"
say "C++ source root: $LEGGED_SRC"
for name in "\${repos[@]}"; do
  dir="$LEGGED_SRC/$name"
  if [[ -d "$dir/.git" && -f "$dir/CMakeLists.txt" ]]; then
    printf '  reuse %s\n' "$name"
  elif [[ -e "$dir" ]]; then
    die "$dir exists but is not a valid Git/CMake checkout; not overwriting"
  elif "$SKIP_CLONE"; then
    die "Missing $dir (--skip-clone)"
  else
    say "Cloning $name"
    git clone -- "$GIT_BASE/$name.git" "$dir"
  fi
done

say "Pinning tested RSL-RL 3.0.1 API; preserving CUDA/Torch/Isaac installations"
python -m pip install --no-deps 'rsl-rl-lib==3.0.1'

say "Compiling/installing C++ pybind into the active Conda environment"
# scikit-build-core and pybind11 are isolated build requirements (pyproject).
# MPC, MuJoCo, Go2 and physical hardware options default OFF.
python -m pip install --no-deps -e "$LEGGED_SRC/legged-runtime-cpp"

say "Installing legged-training CLI in editable mode"
python -m pip install --no-deps -e "$ROOT_DIR"

say "Running doctor (incl. native BatchControlPipeline construction)"
(cd "$ROOT_DIR" && python -m legged_training.cli doctor)
if ! "$SKIP_TESTS"; then
  say "Running Python tests including native C++ parity"
  (cd "$ROOT_DIR" && python -m unittest discover -s tests -v)
fi
if "$SMOKE"; then
  say "Running Isaac Sim one-step headless smoke test"
  (cd "$ROOT_DIR" && python -m legged_training.cli smoke \
    --experiment static_residual_flat --num-envs 1 --steps 1)
fi

say "Installation complete. In new terminal sessions:"
printf '  conda activate %q\n' "$CONDA_ENV_NAME"
printf '  export LEGGED_SRC=%q\n' "$LEGGED_SRC"
printf '  cd %q\n' "$ROOT_DIR"
printf '  legged-train smoke --experiment static_residual_flat --num-envs 4 --steps 300\n'