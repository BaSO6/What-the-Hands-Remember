#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c twins/LOCK.sha256
sha256sum -c references.sha256
mkdir -p logs/twins twins/raw
pids=()
for ((w=0;w<$1;w++));do
    nice -n 8 bash cpu.sh material_twins.py "$w" "$1" "$2" > "logs/twins/$w.log" 2>&1 </dev/null &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
if [[ $rc -ne 0 ]];then tail -n12 logs/twins/*.log;exit 1;fi
[[ $(find twins/raw -name '*.json'|wc -l) == 310 ]]
echo "All 310 historical diagnostic fixtures done."
