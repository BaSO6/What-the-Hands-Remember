#!/usr/bin/env bash
set -euo pipefail
mode="${1:?select audit or replay or closed}"
raw="${2:?supply original DEV31 E1 root}"
here="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 LP_NUM_THREADS=4
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3
export LD_LIBRARY_PATH="/home/ma-user/robot_coupling_20261108/system_libs/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
py="${DEV_PYTHON:-/home/ma-user/robot_coupling_20261108/.venv/bin/python}"
case "$mode" in
 audit) exec "$py" -u "$here/closed_loop.py" audit "$raw" ;;
 replay) exec "$py" -u "$here/vla_replay.py" "$raw" "${3:?supply empty new output path}" ;;
 closed_tap) exec "$py" -u "$here/closed_loop.py" tap "$raw" "${3:?supply empty new output path}" ;;
 closed) exec "$py" -u "$here/closed_loop.py" run "$raw" "${3:?supply empty new output path}" ;;
 *) exit 2 ;;
esac
