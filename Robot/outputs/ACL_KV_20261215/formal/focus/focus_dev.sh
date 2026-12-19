#!/bin/bash
set -euo pipefail
cd /dev/shm/acl_kv_20261215
p=formal/focus
exec 9>"$p"/dev.lock;flock -n 9
for s in spatial object goal 10;do
 sha256sum -c "$p"/{launch,dev}.sha formal/tile/{tuned,weights,freeze,test}.sha formal/{inputs,zemodel}.sha formal/pose/compressors.sha --quiet
 until test "$(nvidia-smi --query-gpu=memory.free -i 1 --format=csv,noheader,nounits)" -gt 28000;do sleep 50;done
 CUDA_VISIBLE_DEVICES=1 nice -n 8 formal/zen_python formal/focus_dev.py "$s"
done
cd "$p";test "$(find development -name '*_?_?.npz' |wc -l)" -eq 80
sha256sum development/*_?_?.npz >results.sha
date -Is >dev_done
