#!/bin/bash
set -euo pipefail
cd /root/kv_mechanism_20261216
p=/dev/shm/acl_kv_20261215/formal/cross_groups
exec 9>"$p"/running.lock;flock -n 9
sha256sum -c plan.sha256 locked.sha256 "$p"/design.sha --quiet
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 46000;do sleep 40;done
date -Is
env/bin/python -u "$p"/interaction.py
cd "$p"
sha256sum -c pred.sha --quiet
test "$(ls measure/*.json|wc -l)" = 128
sha256sum measure/*.json >measure.sha
date -Is >done
