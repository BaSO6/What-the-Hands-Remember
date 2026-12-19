#!/bin/bash
# Offline only. Leave running processes untouched and start after timed replay has ended on this device.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gui=/root/gui_acl_20261216
wait_device() {
 local g="$1" need="$2" tag="$3"
 while [[ ! -s "$gui/run/$tag/dynamic/test.analyzed" ]] || [[ "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "$need" ]];do sleep 40;done
 export CUDA_VISIBLE_DEVICES="$g"
 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
 date -Is
}
exec 9>local.lock
flock -n 9 || exit 14
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
sha256sum -c plan.sha256
sha256sum -c locked.sha256
test -s meta/vla.verified
wait_device 1 49000 qwen
env/bin/python -u src/intervene.py
date -Is
env/bin/python -u src/protect.py
date -Is >results/COMPLETE
cat results/COMPLETE
