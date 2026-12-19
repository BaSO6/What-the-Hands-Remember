set -eu
mkdir -p logs

for j in {0..15};do nohup bash phys/cpu.sh render.py "$j" 16 >logs/render_$j.log 2>&1 </dev/null & done
wait
