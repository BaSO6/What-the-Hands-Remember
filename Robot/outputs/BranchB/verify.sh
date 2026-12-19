#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
call(){ "${PYTHON:-python3}" -B "$@"; }
call - <<'PY'
from memory import *
for key in ('payload','release','inference','semantic','analysis','p0','p1','p2'):
    check(R/(key+'.lock'))
assert SHA(R/'PROTOCOL_ZH.md')==(R/'protocol.sha256').read_text().split()[0]
a,b=merge()
assert b==read(R/'groups.json')
assert [[a[i]for i in group]for group in b['groups']]==read(R/'questions.json')
print('PASS sealed payloads, language provenance and grouping')
PY
call phys/score.py
call phys/audit_trace.py
call score.py p0
call score.py p1
call recheck.py
call audit_scores.py
call phase_codes.py
call mechanism.py
if [ "${1:-}" = "--full" ]; then
  test -d droid/episodes
  call memory.py
fi
echo 'PASS B offline replay'
