from pathlib import Path
from seal import encode,decode,sha
import json,time
def write(check=False):
    f=Path('phys/public.jsonl');v=[json.loads(x) for x in f.read_text().splitlines()]
    assert len(v)==256 and all(i==r['scene']for i,r in enumerate(v))
    b=b''.join(encode(x['history'])for x in v)
    p=Path('results/history.bin');t=p.with_suffix('.lock')
    if not check:
        with p.open('xb')as o:o.write(b)
        with t.open('x')as o:json.dump(dict(t=time.time(),n=256,source=sha(f),memory=sha(p),script=sha(Path('run/seal.py'))),o)
    else:
        d=json.loads(t.read_text())
        assert b==p.read_bytes() and d['memory']==sha(p) and d['source']==sha(f) and d['script']==sha(Path('run/seal.py'))
    print('sealed',sha(p))
if __name__=='__main__':write()
