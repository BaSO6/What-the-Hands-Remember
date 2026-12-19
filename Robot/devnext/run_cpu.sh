#!/usr/bin/env bash
# From the package root. Keep the archived results intact.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
P="${DEV_PYTHON:-python3}"
dst="${1:?supply a new directory}"
mkdir "$dst"
cp -R src input "$dst/"
cd "$dst"; mkdir results
"$P" src/histories.py results/history
"$P" src/projection.py results/history results/projection
"$P" src/ablate.py results/history results/projection results/ablation
"$P" src/transfer.py results/transfer
"$P" src/tables.py
"$P" src/verify.py
"$P" src/figure.py
