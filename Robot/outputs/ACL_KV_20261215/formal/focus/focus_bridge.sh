#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
p=formal/focus_archive/transfer
z=/dev/shm/acl_kv_20261215/formal
h=modelarts/user-job-dir/acl_kv_20261215/formal/focus/transfer
mkdir -p "$p"
until ssh -o ConnectTimeout=15 zenith "cd $z/focus && test -e match0 && test -e match1";do sleep 60;done
ssh zenith "cd $z/focus && grep -h '^MATCH ' parity[01].log" >"$p"/parity
test "$(wc -l <"$p"/parity)" -eq 2
cp "$p"/parity ../../outputs/ACL_KV_20261215/formal/focus/parity.txt
sync_wf () {
 ssh -o ConnectTimeout=15 zenith "cd $z/extra_closed && find . -maxdepth 1 -name '*_?_?_WF3.json' -exec sha256sum {} +" > "$p"/manifest.part || return 1
 mv "$p"/manifest.part "$p"/manifest
 python3 - "$p" <<'PYCODE' || return 1
from pathlib import Path
import re,sys
p=Path(sys.argv[1])
names=[]
for l in (p/'manifest').read_text().splitlines():
 h,f=l.split()
 assert re.fullmatch(r'\./(spatial|object)_[0-9]_[0-4]_WF3.json',f)
 if not (p/f).with_suffix('.sha').is_file():names.append(f+'\n')
(p/'needed').write_text(''.join(names))
PYCODE
 if test -s "$p"/needed;then
   ssh zenith "cd $z/extra_closed && tar -cf - -T -" <"$p"/needed |tar -C "$p" -xf - || return 1
 fi
 (
  cd "$p" || exit 1
  python3 - <<'PY'
from pathlib import Path
import re,hashlib
for l in Path('manifest').read_text().splitlines():
    h,f=l.split();src=Path(f)
    assert re.fullmatch(r'(spatial|object)_[0-9]_[0-4]_WF3.json',src.name)
    assert src.parent==Path('.') and hashlib.sha256(src.read_bytes()).hexdigest()==h
    if not src.with_suffix('.sha').is_file():src.with_suffix('.sha').write_text(h+'\n')
PY
 ) || return 1
 rsync --timeout=180 -a --include='parity' --include='*_?_?_WF3.json' --include='*_?_?_WF3.sha' --exclude='*' "$p/" "huawei-current:$h/" || return 1
 echo "$(date) $(wc -l <"$p"/manifest)"
}
while true;do
 if sync_wf && test "$(wc -l <"$p"/manifest)" -eq 100 && ssh -o ConnectTimeout=15 huawei-current "test -f $h/done";then break;fi
 sleep 150
done
