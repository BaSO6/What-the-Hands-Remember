#!/bin/bash
set -euo pipefail
exec 9>local.lock
flock -n 9 || exit 14
gui=/root/gui_acl_20261216
source env/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
date -Is
sha256sum -c plan.sha256
sha256sum -c locked.sha256
python -m pip freeze >logs/env.txt
echo waiting
while true;do
 if [[ -s meta/vla.verified ]];then
    for g in 0 1;do
        tag=tars
        if [[ "$g" = 1 ]];then tag=qwen;fi
        if [[ -s "$gui/width/$tag/summary.json" ]] && [[ "$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1300 ]];then
            export CUDA_VISIBLE_DEVICES="$g"
            break 2
        fi
    done
 fi
 sleep 45
done
date -Is
echo "OpenVLA on GPU $g"
sha256sum -c plan.sha256
sha256sum -c locked.sha256
python -u src/intervene.py
date -Is
python -u src/protect.py
date -Is >results/COMPLETE
cat results/COMPLETE
