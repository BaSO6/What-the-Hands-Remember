#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c compact/LOCK.sha256
sha256sum -c references.sha256
mkdir -p logs compact/predictions compact/isolated/data
cp cpu.sh memory.py methods.py baseline.py action_model.py predict.py compact_policy.py compact_predict.py instructions.json compact/isolated/
cp data/dev.npz data/dev_y.npz compact/isolated/data/
while read -r tag n seed; do
    if [[ ! -e $tag ]]; then
        bash generate.sh "$tag" "$n" "$seed" 24
    else
        [[ "$(cut -f1-3 "$tag/setup.tsv")" == "$(printf '%s\t%s\t%s' "$tag" "$n" "$seed")" ]]
        [[ $(find "$tag/private" -name '*.json' | wc -l) -eq $n ]]
    fi
    if [[ ! -e data/$tag.npz ]]; then bash cpu.sh memory.py "$tag" "data/$tag.npz" "$n"; fi
    cp "data/$tag.npz" compact/isolated/data/
    if [[ ! -e compact/predictions/$tag.npz ]]; then
        if [[ ! -e compact/isolated/compact/predictions/$tag.npz ]]; then
            (cd compact/isolated && bash cpu.sh compact_predict.py "$tag")
        fi
        cp "compact/isolated/compact/predictions/$tag.npz" compact/predictions/
    fi
    sha256sum "data/$tag.npz" "compact/predictions/$tag.npz" > "compact/predictions/$tag.sha256"
    echo "$tag predictions sealed"
done < <(bash cpu.sh -c 'import json;[print(*b) for b in json.load(open("compact/plan.json"))["blocks"]]')
cat compact/predictions/*.sha256 > compact/PREDICTIONS.sha256
sha256sum -c compact/PREDICTIONS.sha256
echo 'Publish both predictions before running compact_release.sh.'
