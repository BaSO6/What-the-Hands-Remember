#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=run:base:stream:certificate OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export WORKERS="${WORKERS:-5}"
run_python(){ "${PYTHON:-python3}" -B "$@"; }
if [ "${1:-}" == "--full" ];then
  test -d phys/data && test -d stream/phys/data || { echo 'Full trajectory directories required';exit 2; }
  run_python phys/verify.py --jobs "$WORKERS"
  run_python stream/phys/verify.py --jobs "$WORKERS"
  run_python run/perception.py verify
  run_python stream/pre.py --verify
  run_python external/items.py --verify
  run_python external/confirm/check.py --verify
  run_python run/demo.py --verify
fi
run_python run/commit.py --verify
run_python run/outcome.py --verify
run_python stream/run_online.py --verify
run_python stream/evaluate.py --verify
run_python stream/update_witness.py --verify
run_python matched/panel.py --verify
run_python matched/score_first.py --verify
run_python certificate/bellman.py --verify
run_python certificate/verify.py
run_python certificate/memory.py --verify
run_python certificate/myopic.py --verify
run_python certificate/stress.py --verify
run_python stream_cert/verify.py
run_python stream_cert/moments.py
run_python stream_cert/crosscheck.py
run_python external/analyze.py --verify
run_python external/confirm/analyze.py --verify
echo 'PASS all requested checks'
