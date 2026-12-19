#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=run:base OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"${PYTHON:-python3}" -B run/audit.py "$@"
