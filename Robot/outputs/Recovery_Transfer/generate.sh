#!/usr/bin/env bash
# Run one new simulation split. Never overwrite an existing tree.
set -euo pipefail
cd "$(dirname "$0")"
split=$1
n=$2
seed=$3
workers=$4
[[ $split =~ ^[a-z][a-z0-9_]+$ && $n -gt 0 && $workers -gt 0 && ! -e $split ]] || exit 2
mkdir -p "logs/$split"
mkdir "$split"
printf '%s\t%s\t%s\t%s\n' "$split" "$n" "$seed" "$workers" > "$split/setup.tsv"
pids=()
for ((w=0;w<workers;w++)); do
    bash cpu.sh physics.py "$split" "$w" "$workers" "$n" "$seed" > "logs/$split/$w.log" 2>&1 < /dev/null &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then tail -n 10 "logs/$split/"*.log; exit 1; fi
[[ $(find "$split/public/" -name rec.json | wc -l) == "$n" ]]
[[ $(find "$split/private/" -name '*.json' | wc -l) == "$n" ]]
echo "Completed $split, $n scenes, seed $seed."
