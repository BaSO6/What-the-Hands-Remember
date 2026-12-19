#!/bin/bash
set -euo pipefail
while [[ ! -s results/COMPLETE ]];do sleep 30;done
while [[ "$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 48000 ]];do sleep 30;done
(
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum -c locked.sha256
sha256sum -c dose.sha256
date -Is
env/bin/python -u src/dose.py
date -Is >results/dose.done
)
cd ../gui_acl_20261216
bash width_offline.sh qwen >logs/qwen.width.offline 2>&1
