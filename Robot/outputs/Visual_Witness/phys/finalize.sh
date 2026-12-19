#!/bin/bash
# Run after launch.sh. The final physics scores must be kept from the planner.
set -eu -o pipefail
cd "$(dirname "$0")"
for step in $(seq 1 600); do
  n=$(find data -name branches.lock | wc -l)
  if (( n == 24 )); then break; fi
  if grep -l -E 'Traceback|Error' logs/p[0-9]*.log; then exit 1; fi
  sleep 1
done
test "$n" -eq 24
bash cpu.sh combine.py seal | tee logs/seal.log
declare -a tasks=()
for k in 0 64 255; do
    bash cpu.sh replay.py "$k" >"logs/replay$k.log" 2>&1 &
    tasks+=("$!")
done
bash cpu.sh verify.py --jobs 10 --export | tee logs/verify.log
bash cpu.sh diagnostics.py --export | tee logs/diagnostics.log
for p in "${tasks[@]}"; do wait "$p"; done
echo 'Verified all scenes. Replays passed.'
