set -eu
cd ~/work/hands_20261218;source env.sh
export PYTHONPATH=$PWD/visual/base:$PYTHONPATH
cd visual
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for m in qwen gemma;do i=0;[[ "$m" == gemma ]] && i=1; CUDA_VISIBLE_DEVICES=$i nohup "$PY" -B -u external/probe.py "$m" >external/logs/$m.log 2>&1 </dev/null & echo $!;done
