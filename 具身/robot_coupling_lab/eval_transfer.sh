#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:?worker number required}" in
  0) modes=(teacher sequence) ;;
  1) modes=(probabilities hidden probabilities_hidden) ;;
  *) exit 2 ;;
esac
for mode in "${modes[@]}"; do
  if [[ "$mode" == teacher ]]; then
    adapter="runs/transfer_expert_v2/teacher_adapter/teacher"
  else
    adapter="runs/transfer_expert_v2/student_${mode}/${mode}"
  fi
  bash run_python.sh collect.py --run "dev_transfer_${mode}_v1" --tasks 6,7 --initial-states 0,1,2 \
    --adapter "$adapter" > "logs/dev_transfer_${mode}_v1.log" 2>&1
done
