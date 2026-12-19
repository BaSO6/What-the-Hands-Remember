#!/bin/bash
set -eu
test ! -e data
mkdir -p data logs
sha256sum run.py tri.py cpu.sh launch.sh > source.sha256
for w in {0..23};do
  nohup bash cpu.sh run.py "$w" >logs/p$w.log 2>&1 </dev/null &
  echo "$w $!"
  sleep 0.05
done
