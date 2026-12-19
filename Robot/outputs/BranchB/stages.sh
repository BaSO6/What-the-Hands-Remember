#!/bin/bash
set -eu
cd ~/work/hands_20261218/branchB
for stage in p0 p1;do
 if [ "$stage" = p0 ]; then
  for m in gemma qwen;do
    until grep -q "FINISHED p0 $m " logs/$m-p0.log;do
      if grep -q 'Traceback' logs/$m-p0.log;then echo "Check $m";exit 2;fi
      sleep 4
    done
  done
 fi
 date -u
 bash ../visual/phys/cpu.sh score.py "$stage"
 sha256sum $stage.lock
 date -u
done
