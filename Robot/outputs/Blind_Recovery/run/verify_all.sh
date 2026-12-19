#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=${PYTHON:-python3}
"$P" -B run/verify.py
