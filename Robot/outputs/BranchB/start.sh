#!/bin/bash
set -eu
cd ~/work/hands_20261218
source env.sh
export PYTHONPATH=$PWD/branchB:$PYTHONPATH HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for m in qwen gemma;do
  i=0; if [[ "$m" == gemma ]];then i=1; fi
  CUDA_VISIBLE_DEVICES=$i nohup "$PY" -B -u branchB/infer.py "$m" "$@" > "branchB/logs/$m-$1.log" 2>&1 </dev/null & echo $!
done
