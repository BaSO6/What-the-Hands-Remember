#!/usr/bin/env bash
# Run in the isolated experimental workdir after both model-response sets and physical seals exist.
set -eu
source env.sh
for i in $(seq 1 300);do
    if grep -q '^Captured 800' logs/hold_render.log;then break;fi
    if grep -q '^Traceback ' logs/hold_render.log;then exit 3;fi
    sleep 2
done
grep -q '^Captured 800' logs/hold_render.log
tail -n +2 out/held/locked.txt |sha256sum --check --quiet
pids=""
for spec in 'g g 3 gg' 'q g 3 qg' 'q q 0 qq';do
    set -- $spec
    "$PY" -B main/ledger_h.py run out/held/events out/held/$1enc out/held/$2sem "$3" 1 out/held/$4 >logs/run_$4.log 2>&1 &
    pids="$pids $!"
done
for pid in $pids;do wait "$pid";done
for variant in gg qg qq;do test -s out/held/$variant/closed.json;done
(date -u;sha256sum out/held/*/closed.json out/held/*/*.jsonl) > out/held/pre_score.sha256
echo 'all decisions sealed'
"$PY" -B main/pack_hold.py score
pids=""
for v in gg qg qq;do
    "$PY" -B main/ledger_h.py score out/held/$v panda/endpoints800.csv > logs/scored_$v.log 2>&1 &
    pids="$pids $!"
done
for pid in $pids;do wait "$pid";done
echo 'Finished scoring 3 panels'
