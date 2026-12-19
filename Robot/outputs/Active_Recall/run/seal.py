"""Before target instructions. Fixed 11-bit code, delivered as two bytes per episode. No tests or endpoints read."""
from pathlib import Path
import hashlib,time,json,sys,itertools
P=list(itertools.permutations(range(3)))
def encode(h):
    assert len(h)==3 and sorted(r['slot'] for r in h)==[0,1,2]
    x=P.index(tuple(r['slot'] for r in h))
    for k in ('signed_mm','distance_mm'):
        assert len(set(abs(r[k])for r in h))==3
        x=x*6+P.index(tuple(r['slot']for r in sorted(h,key=lambda r:abs(r[k]))))
    signs=sum(int(r['signed_mm']>0)<<r['slot']for r in h)
    return (8*x+signs).to_bytes(2,'big')
def decode(b):
    assert len(b)==2
    x,s=divmod(int.from_bytes(b,'big'),8);assert x<216
    return [list(P[i]) for i in (x//36,x//6%6,x%6)],[(s>>i)&1 for i in range(3)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stream(p):
    raw=p.read_bytes()
    assert len(raw)%2==0
    return [decode(raw[i:i+2])for i in range(0,len(raw),2)]
def seal():
    for name,src,n in [('dev','phys/dev/public.jsonl',12),('test','phys/public.jsonl',192)]:
        records=list(map(json.loads,Path(src).read_text().splitlines()))
        assert len(records)==n and all(x['scene']==i for i,x in enumerate(records))
        path=Path('results')/(name+'.bin')
        with path.open('xb')as f:
            for r in records:f.write(encode(r['history']))
        with path.with_suffix('.lock').open('x')as f:
            json.dump(dict(n=n,created=time.time(),bytes=2,source=sha(Path(src)),writer=sha(Path(__file__)),sealed=sha(path)),f,indent=2)
        print(name,len(stream(path)),sha(path))
if __name__=='__main__':seal()
