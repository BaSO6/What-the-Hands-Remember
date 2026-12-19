#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
py=/home/ma-user/robot_coupling_20261108/.venv/bin/python
exec 5>.response_even_analysis.lock
flock -n 5
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
status() {
 "$py" - "$1" <<'PY'
from datetime import datetime,timezone
import json,sys
from pathlib import Path
p=Path('EVEN_ANALYSIS_STATUS.json')
q=p.with_suffix('.tmp')
q.write_text(json.dumps(dict(stage=sys.argv[1],time_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
q.replace(p)
PY
}
trap 'status "ERROR_REVIEW_LOGS_line_${LINENO}"' ERR
status WAITING_FOR_COMPLETE_D1_DEV_GRID
while true; do
 ready=$("$py" - <<'PY'
import json
from pathlib import Path
p=Path('OPPORTUNITY_PIPELINE_STATUS.json')
s=json.loads(p.read_text())['stage'] if p.exists() else ''
if s.startswith('ERROR'):print('error')
else:
 p=Path('terminal_d1_fixed6/PROGRESS.json')
 q=json.loads(p.read_text()) if p.exists() else {}
 if q.get('errors'):print('error')
 elif q.get('complete_worlds')==32 and q.get('paired_checkpoints')==128:print('ready')
 else:print('wait')
PY
)
 if [[ "$ready" == error ]]; then status UPSTREAM_ERROR_REVIEW_REQUIRED; exit 1; fi
 if [[ "$ready" == ready ]]; then break; fi
 sleep 30
done
test -f ../gct_v21_final_icml_20261117/audit/BLIND_HOLD.json
status VERIFYING_ODD_AND_EVEN_RESPONSE_GEOMETRY
"$py" local_response_geometry.py > local_geometry_analysis.log 2>&1
"$py" analysis_integrity_smoke_v2.py > analysis_integrity_smoke_v2.log 2>&1
status EVALUATING_EQUAL_CAPACITY_ODD_AND_EVEN_STUDENTS
"$py" -u response_grid_analysis_v2.py > response_grid_analysis_v2.log 2>&1
status COMPLETE_DEV_EXTENSION_REVIEW_REQUIRED_BEFORE_METHOD_FREEZE
