from pathlib import Path
import json,random,hashlib
raw=Path('tables/key.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='d0d90416d0f1b3699b14210b830d1df06ff1cab8423d9ca0f4d7616ac48c8a5c'
Z=[r['text'] for r in json.loads(raw)]
random.Random(130719).shuffle(Z)
Path('tables/questions.json').write_text(json.dumps(Z,ensure_ascii=False))
