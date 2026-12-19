#!/usr/bin/env bash
# Run from this directory. This command stops before scoring or extracting any test labels.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c FREEZE.sha256
if [[ -e references.npz ]]; then sha256sum -c references.sha256; fi
mkdir -p logs predictions isolated/data
cp cpu.sh memory.py action_model.py methods.py baseline.py predict.py instructions.json isolated/
cp data/dev.npz data/dev_y.npz isolated/data/
while read -r tag n seed; do
    if [[ ! -e $tag ]]; then
        bash generate.sh "$tag" "$n" "$seed" 24
    else
        # Resuming strictly the same simulation after a process interruption is allowed.
        [[ "$(cut -f1-3 "$tag/setup.tsv")" == "$(printf '%s\t%s\t%s' "$tag" "$n" "$seed")" ]]
        [[ $(find "$tag/private" -name '*.json' | wc -l) -eq $n ]]
    fi
    if [[ ! -e data/$tag.npz ]]; then bash cpu.sh memory.py "$tag" "data/$tag.npz" "$n"; fi
    cp "data/$tag.npz" isolated/data/
    if [[ ! -e predictions/$tag.npz ]]; then
        if [[ ! -e isolated/predictions/$tag.npz ]]; then
            (cd isolated && bash cpu.sh predict.py "$tag")
        fi
        cp "isolated/predictions/$tag.npz" "isolated/predictions/$tag.timing.json" predictions/
    fi
    sha256sum "data/$tag.npz" "predictions/$tag.npz" > "predictions/$tag.sha256"
    echo "$tag predictions sealed"
done < <(bash cpu.sh -c 'import json;[print(*b) for b in json.load(open("plan.json"))["blocks"]]')
cat predictions/*.sha256 > PREDICTIONS.sha256
sha256sum -c PREDICTIONS.sha256
echo 'Both blocks are sealed. Publish predictions and verify them before running score_run.sh.'
