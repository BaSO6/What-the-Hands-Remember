#!/bin/bash
set -eu
cd ~/work/hands_20261218/branchB
for m in gemma qwen;do
  until grep -q "FINISHED p2 $m " logs/$m-p0.log;do
    if grep -q 'Traceback' logs/$m-p0.log logs/gates.log;then echo "Check $m";exit 2;fi
    sleep 4
  done
done
date -u
bash ../visual/phys/cpu.sh factorial.py
export PYTHON=$HOME/robot_coupling_20261108/.venv/bin/python
bash verify.sh --full >logs/verification.log 2>&1
tail -1 logs/verification.log
date -u
