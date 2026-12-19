#!/usr/bin/env bash
set -euo pipefail
P="${DEV_PYTHON:-python3}"
out="${1:?Choose a new directory outside the reference run}"
mkdir "$out"
cp -R inputs code gpu protocol "$out/"
mkdir "$out/models" "$out/results"
cp results/G1_prefix.json results/G1_dispatch.json "$out/results/"
cd "$out"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
for part in a1 crossfit a2 a3 tables freeze_candidate numerical verify diagnostics figure; do
  "$P" "code/$part.py"
done
