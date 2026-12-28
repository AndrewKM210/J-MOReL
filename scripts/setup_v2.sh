#!/usr/bin/env bash
# Reproducible Linux setup for exact OpenAI Gym -v2 (MuJoCo 2.1.0 + mujoco-py)
# paper experiments in Python 3.10.
#
# Usage:
#   bash scripts/setup_v2.sh
#
# Optional environment overrides:
#   ENV_DIR           Target Python 3.10 environment path (default: ./env_v2)
#   MUJOCO_DIR        MuJoCo 2.1.0 install root (default: $HOME/.mujoco)
#   DYNAMICS_REPO_DIR Path to dynamics-ensembles-rl clone (default: ../dynamics-ensembles-rl)
#   TORCH_INDEX_URL   PyTorch wheel index (default: https://download.pytorch.org/whl/cu124)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-${REPO_ROOT}/env_v2}"
MUJOCO_DIR="${MUJOCO_DIR:-${HOME}/.mujoco}"
DYNAMICS_REPO_DIR="${DYNAMICS_REPO_DIR:-${REPO_ROOT}/../dynamics-ensembles-rl}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

echo "=== 1/5 Installing system OpenGL/OSMesa & build dependencies (Ubuntu/Debian) ==="
if command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    fi
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        libosmesa6-dev libgl1 libglew-dev libglfw3 patchelf build-essential curl bzip2
else
    echo "Skipping apt-get (non-Debian system). Ensure OSMesa, OpenGL, GLEW, GLFW, and patchelf are installed."
fi

echo "=== 2/5 Installing MuJoCo 2.1.0 binary into ${MUJOCO_DIR} ==="
mkdir -p "${MUJOCO_DIR}"
if [ ! -d "${MUJOCO_DIR}/mujoco210" ]; then
    curl -fLs https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz | tar -xz -C "${MUJOCO_DIR}"
fi
export LD_LIBRARY_PATH="${MUJOCO_DIR}/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"

echo "=== 3/5 Creating isolated Python 3.10 environment at ${ENV_DIR} ==="
if ! command -v micromamba >/dev/null 2>&1; then
    MAMBA_BIN="${HOME}/.local/bin/micromamba"
    mkdir -p "$(dirname "${MAMBA_BIN}")"
    curl -fLs https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$(dirname "${MAMBA_BIN}")" --strip-components=1 bin/micromamba
    export PATH="$(dirname "${MAMBA_BIN}"):${PATH}"
fi
if [ ! -d "${ENV_DIR}" ]; then
    micromamba create -y -p "${ENV_DIR}" -c conda-forge python=3.10
fi

PIP="${ENV_DIR}/bin/pip"
PY="${ENV_DIR}/bin/python"

echo "=== 4/5 Installing PyTorch + gym==0.23.1 + mujoco-py==2.1.2.14 ==="
"${PIP}" install --no-cache-dir -q torch --index-url "${TORCH_INDEX_URL}"
"${PIP}" install --no-cache-dir -q "cython<3" "setuptools<70" wheel "numpy==1.26.4"
CFLAGS="-Wno-error=incompatible-pointer-types" "${PIP}" install --no-cache-dir -q \
    "gym==0.23.1" "mujoco-py==2.1.2.14" omegaconf tabulate scipy tqdm pandas matplotlib h5py pytest

if [ ! -d "${DYNAMICS_REPO_DIR}" ]; then
    echo "Cloning dynamics-ensembles-rl into ${DYNAMICS_REPO_DIR}..."
    git clone https://github.com/AndrewKM210/dynamics-ensembles-rl.git "${DYNAMICS_REPO_DIR}"
fi
"${PIP}" install --no-cache-dir -q --no-deps -e "${DYNAMICS_REPO_DIR}"

echo "=== 5/5 Pre-compiling mujoco-py & verifying real -v2 environments ==="
CFLAGS="-Wno-error=incompatible-pointer-types" "${PY}" -c "
import sys, torch
sys.path.insert(0, '${REPO_ROOT}')
from envs.gym_env import GymEnv
for name in ('Hopper-v2', 'Walker2d-v2', 'HalfCheetah-v2'):
    e = GymEnv(name)
    o = e.reset(seed=123)
    o2, r, d, _ = e.step(e.action_space.sample())
    assert not e._is_gymnasium, f'ERROR: fell back to gymnasium for {name}!'
    print(f'  VERIFIED REAL -v2: {e.env_id} | obs={o.shape} | legacy_gym=True')
print('CUDA GPUs available:', torch.cuda.device_count())
"
echo "=== setup_v2.sh COMPLETE ==="
echo "Export before running:"
echo "  export LD_LIBRARY_PATH=\"${MUJOCO_DIR}/mujoco210/bin:/usr/lib/nvidia:\${LD_LIBRARY_PATH:-}\""
echo "  ${PY} train_morel.py ..."
