#!/usr/bin/env bash
set -eu
LAB="${PANDA_LAB:-$HOME/robot_coupling_20261108}"
export LD_LIBRARY_PATH="$LAB/system_libs/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
exec "$LAB/.venv/bin/python" -B -u "$@"
