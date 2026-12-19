#!/bin/bash
set -euo pipefail
g=$1;m=$2;lane=$3;p=formal/focus
exec 9>"$p"/"$m-$g-$lane".lock;flock -n 9
case "$m" in
Correct3) dest=formal/corr/closed; tags="formal/tile/weights.sha formal/tile/freeze.sha formal/tile/test.sha formal/inputs.sha formal/zemodel.sha formal/corr/dry.sha formal/corr/run.sha formal/corr/protocol.sha";;
WF3|KVQuant3) dest=formal/extra_closed;tags="formal/panel.sha formal/arms.sha formal/base.sha formal/plus_calc.sha formal/plus_exec.sha next/local_fit.sha";;
*) exit 43;;
esac
case "$lane" in
0) order='10 spatial goal object';;
1) order='goal object spatial 10';;
2) order='spatial 10 goal object';;
3) order='object goal 10 spatial';;
esac
sha256sum -c "$p"/launch.sha $tags --quiet
for s in $order;do
  if test "$(find "$dest" -name "${s}_?_?_${m}.json" |wc -l)" -eq 50;then continue;fi
  until test "$(nvidia-smi --query-gpu=memory.free -i "$g" --format=csv,noheader,nounits)" -gt 31500;do sleep 55;done
  echo "$(date -Is) start $g $s $m"
  if test "$m" = Correct3;then
    CUDA_VISIBLE_DEVICES=$g formal/zen_python formal/corr_roll.py "$s" "$m" >>"$p"/"$m-$g-$lane-$s".log 2>&1
  else
    sha256sum -c formal/inputs-"$s".sha --quiet
    bash formal/start.sh "$g" formal/plus_rollout.py "$s" "$m" >>"$p"/"$m-$g-$lane-$s".log 2>&1
  fi
done
echo "$(date -Is) done $g $m $lane"
