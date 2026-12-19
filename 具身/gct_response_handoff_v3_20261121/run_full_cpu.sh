#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 5>.v3_cpu.lock
flock -n 5
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/ma-user/robot_coupling_20261108/.venv/bin/python
until "$py" -c 'import json; from pathlib import Path; p=Path("../gct_opportunity_dynamics_20261120"); d=json.loads((p/"terminal_d1_fixed6/PROGRESS.json").read_text()); assert not d["errors"] and d["complete_worlds"]==32 and d["paired_checkpoints"]==128' 2>/dev/null; do
 if grep -q ERROR ../gct_opportunity_dynamics_20261120/OPPORTUNITY_PIPELINE_STATUS.json; then exit 1; fi
 sleep 45
done
"$py" deployment_audit_v3.py complete32
"$py" -u matched_basis_value_v3.py complete32
