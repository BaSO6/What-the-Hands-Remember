#!/usr/bin/env bash
set -eu
source env.sh
name=$1
case "$name" in
  qwen) export CUDA_VISIBLE_DEVICES=0 ;;
  gemma) export CUDA_VISIBLE_DEVICES=1 ;;
  *) exit 2 ;;
esac
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p jobs/"$name" logs
exec "$PY" -u -B main/engine_h.py "$name"
