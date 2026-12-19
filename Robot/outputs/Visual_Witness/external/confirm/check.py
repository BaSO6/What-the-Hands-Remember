from pathlib import Path
import json,hashlib,sys
D=Path('external/confirm')
def check():
    files=[D/f for f in ['PROTOCOL.md','generate.py','check.py','repeat.py','meta.json','third_choice.py','probe_alt.py','analyze.py']]
    files+=list(Path('external')/p for p in ('items.py','probe.py','flickr/meta.json','third/third_model.py'))
    assert all(p.exists()for p in files)
    a=set()
    for p in [Path('external/flickr'),D]:
        for r in json.loads((p/'meta.json').read_text()):
            for k in 'abx':
                b=r[k+'_sha'];assert b not in a;a.add(b)
                if p==D:assert hashlib.sha256((D/r[k]).read_bytes()).hexdigest()==b
    assert len(a)==720
    return {str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in files}
if __name__=='__main__':
    out=D/'lock.json';d=check()
    if '--verify'in sys.argv:assert d==json.loads(out.read_text())
    else:
        with out.open('x')as p:json.dump(d,p,indent=1)
    print(hashlib.sha256(out.read_bytes()).hexdigest())
