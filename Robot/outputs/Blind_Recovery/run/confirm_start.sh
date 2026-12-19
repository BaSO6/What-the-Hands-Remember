set -eu
cd ~/work/hands_20261218;source env.sh
export PYTHONPATH=$PWD/main:$PYTHONPATH
cd blind
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p results/confirm
for m in qwen gemma;do i=0;[[ "$m" == gemma ]] && i=1; CUDA_VISIBLE_DEVICES=$i nohup "$PY" -B -u run/confirm_gpu.py "$m" >logs/confirm_$m.log 2>&1 </dev/null & echo $!;done
