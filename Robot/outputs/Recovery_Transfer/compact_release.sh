#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c compact/LOCK.sha256
sha256sum -c compact/PREDICTIONS.sha256
while read -r tag n seed; do
    grep -Fq "  compact/predictions/$tag.npz" compact/PREDICTIONS.sha256
    bash cpu.sh outcomes.py "$tag" "data/${tag}_y.npz" "$n" "$seed"
done < <(bash cpu.sh -c 'import json;[print(*b) for b in json.load(open("compact/plan.json"))["blocks"]]')
bash cpu.sh compact_score.py
sha256sum data/jade_y.npz data/coral_y.npz compact/results/* > compact/RESULTS.sha256
