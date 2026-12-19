set -eu
for m in gemma qwen; do
  for i in 01b 02 03 04;do test -e "$m/$i.done";done
done
sha256sum -c results/protocol.lock
sha256sum -c results/novel_protocol.lock
"$PY" -B run/decide.py
"$PY" -B run/newdecide.py
