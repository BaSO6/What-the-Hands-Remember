#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c FREEZE.sha256
sha256sum -c PREDICTIONS.sha256
while read -r tag n seed; do
    [[ -e predictions/$tag.npz ]]
    grep -Fq "  predictions/$tag.npz" PREDICTIONS.sha256
    bash cpu.sh outcomes.py "$tag" "data/${tag}_y.npz" "$n" "$seed"
done < <(bash cpu.sh -c 'import json;[print(*b) for b in json.load(open("plan.json"))["blocks"]]')
bash cpu.sh evaluate.py
sha256sum results/* > RESULTS.sha256
