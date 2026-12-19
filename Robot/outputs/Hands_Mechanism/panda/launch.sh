#!/usr/bin/env bash
# A new destination, count and independent integer seed are required.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ "$#" == 3 ]] || { echo "Usage: bash launch.sh NEW_DIR COUNT NEW_SEED"; exit 2; }
folder="$1"; n="$2"; seed="$3"
[[ "$folder" =~ ^[a-zA-Z][a-zA-Z0-9_-]*$ && "$n" =~ ^[1-9][0-9]*$ && "$seed" =~ ^[1-9][0-9]*$ ]] || exit 3
[[ "$seed" != 1841 && "$seed" != 1812202601 ]] || { echo "Seed used for calibration or development";exit 3; }
sha256sum --check --quiet frozen.sha256
mkdir "$folder"
mkdir "$folder/private"
printf '%s %s %s\n' "$folder" "$n" "$seed" > "$folder/command.txt"
trap 'echo "Job interrupted. Private diagnostic logs preserved." > "$folder/FAILED"' ERR
bash cpu.sh panda.py "$folder/private/run" --seed "$seed" --n "$n" --replay --keep-controls > "$folder/private/sim.log" 2>&1
bash cpu.sh verify.py "$folder/private/run" > "$folder/private/check.log" 2>&1
bash cpu.sh seal.py "$folder" "$n" "$seed"
echo "READY $folder/public: $n distinct scenes. No scores disclosed."
