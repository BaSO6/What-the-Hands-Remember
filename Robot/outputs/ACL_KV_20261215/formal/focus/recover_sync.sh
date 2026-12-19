#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
p=formal/recover
r=modelarts/user-job-dir/acl_kv_20261215/formal/recover
mkdir -p "$p/closed"
function fetch_rollouts {
 rsync -a --timeout=180 --include='10_9_?_Correct3.json' --exclude='*' "huawei-current:$r/closed/" "$p/closed/" || return 1
 date "+%Y-%m-%dT%H:%M:%S%z" >formal/focus_archive/hw.time
 ../g12/py/bin/python formal/focus_status.py || return 1
 test -e formal/focus_archive/ready || return 1
 ssh -o ConnectTimeout=15 huawei-current "cd $r && sha256sum closed/10_9_?_Correct3.json" >"$p/results.part" || return 1
 test "$(wc -l <"$p/results.part")" -eq 4 || return 1
 mv "$p/results.part" "$p/results.sha"
 rsync -a --timeout=180 --include='launch.sha' --include='g?.log' --exclude='*' "huawei-current:$r/" "$p/" || return 1
 for g in 0 1; do grep -q '^MATCH Correct3 10_9_0 28114944 10$' "$p/g$g.log" || return 1;done
}
until fetch_rollouts;do sleep 75;done
(cd "$p";shasum -a 256 -c results.sha >verify.log)
shasum -a 256 -c "$p/launch.sha"
../g12/py/bin/python -W error::RuntimeWarning formal/focus_score.py
../g12/py/bin/python formal/focus_status.py
