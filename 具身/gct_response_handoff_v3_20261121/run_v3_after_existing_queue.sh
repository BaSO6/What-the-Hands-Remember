#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
old=../gct_opportunity_dynamics_20261120
py=/home/ma-user/robot_coupling_20261108/.venv/bin/python
exec 5>.v3_gpu_queue.lock
flock -n 5
stage=waiting_for_original_duration_queue
status(){ "$py" -c 'import json,sys,os,datetime; p="GPU_QUEUE_STATUS.json";open(p+".tmp","w").write(json.dumps(dict(stage=sys.argv[1],time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())));os.replace(p+".tmp",p)' "$1"; }
trap 'status "error_${stage}_line_${LINENO}"' ERR
status "$stage"
# Original duration process already holds this lock while waiting for D1.
exec 6<"$old/.duration_followup.lock"
flock -x 6
"$py" - <<'PY'
from pathlib import Path
import json
p=Path('../gct_opportunity_dynamics_20261120')
assert json.loads((p/'terminal_d1_fixed6/PROGRESS.json').read_text())['complete_worlds']==32
plan=json.loads((p/'DURATION_SUBSET_PLAN.json').read_text())['worlds']
for d in (3,6):
 for w in plan:
  for c in w['checkpoints']:
   r=json.loads((p/f'terminal_d{d}_fixed6'/w['case']['episode']/f"cut{c['step']:03d}"/'PAIR.json').read_text())
   assert r['completed'] and r['recorded_branches']==16 and r['duration']==d and r['terminal_evaluated']
PY
exec 9<../gct_feedback_identification_20261118/.feedback_gpu1.lock
flock -x 9
exec 8<../gct_v21_final_icml_20261117/.v21_gpu1.lock
flock -x 8
while nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '^[[:space:]]*[0-9]+[[:space:]]*$'; do sleep 45; done
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYOPENGL_PLATFORM=osmesa MUJOCO_GL=osmesa
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LIBERO_CONFIG_PATH="$(cd "$old/gpu_libero_config" && pwd)"
export V21_OUTPUT_ROOT="$PWD/runtime_dev"
for stage in smoke short terminal; do
 status "$stage"
 "$py" -u observable_candidate_runner_v3.py "$stage" > "$stage.log" 2>&1
 if [[ "$stage" != smoke ]]; then
   env CUDA_VISIBLE_DEVICES= "$py" pilot_analysis_v3.py "$stage" > "analysis_$stage.log" 2>&1
 fi
done
env CUDA_VISIBLE_DEVICES= "$py" handoff_factorial_v3.py > pilot_selection.log 2>&1
status pilot_complete
