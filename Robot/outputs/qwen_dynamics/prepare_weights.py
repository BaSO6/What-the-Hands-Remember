"""Optional. Download only the exact public snapshots used here and verify all file hashes."""
import os,hashlib,subprocess,json
from pathlib import Path
r=Path(__file__).resolve().parent
cfg=json.loads((r/'design/protocol.json').read_text())
paths=json.loads((r/'design/weights_sha256.json').read_text())
base=Path(os.environ['WS'])
for key,rev in [('model','revision'),('semantic','semantic_revision')]:
    repo=cfg[key];revision=cfg[rev]
    p=base/repo.split('/')[-1]
    p.mkdir(parents=True,exist_ok=True)
    for name,digest in paths[p.name].items():
        f=p/name
        g=f.with_suffix(f.suffix+'.part')
        if not f.exists():
            subprocess.run(['curl','-fLsS','--retry','2','-o',str(g),f'https://huggingface.co/{repo}/resolve/{revision}/{name}'],check=True)
        hasher=hashlib.sha256()
        with (f if f.exists() else g).open('rb') as h:
            for block in iter(lambda:h.read(1<<22),b''):hasher.update(block)
        if hasher.hexdigest()!=digest:raise ValueError(str(f)+' does not match the experiment snapshot')
        if not f.exists():g.replace(f)
        print('OK',repo,name)
