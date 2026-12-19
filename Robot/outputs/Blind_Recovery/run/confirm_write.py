"""Freeze a memory code without seeing the incoming task menu, language or outcome data."""
from seal import *
from compression import hamming,pam
import numpy as np
def make():
    C=json.loads(Path('tables/compression.json').read_text())
    D=json.loads(Path('tables/witness.json').read_text())
    O=np.array(D['worlds']).reshape(216,9);P=np.array(D['answers']).T
    pairs=[(i,j)for i,j in itertools.combinations([0,2,3,5,6,8],2)if i//3!=j//3]
    G=np.array([(O[:,i]==O[:,j]).astype(int)for i,j in pairs]).T
    dist=hamming(P)+2*hamming(G)
    best=None
    for s in C['protocol']['starts']:
        p,c=pam(dist,s)
        if best is None or (c[-1],p)<best:best=(c[-1],p)
    C['prototypes']['relation']=best[1]
    C['codes']['relation']=dist[:,best[1]].argmin(1).tolist()
    return {k:dict(codes=v,prototypes=C['prototypes'][k])for k,v in C['codes'].items()}
def write(check=False):
    c=make()
    src=Path('phys/confirm/public.jsonl')
    assert sha(src)=='2aded553a831796ac5d4d50c6b61b532f9f7276182d6fad4355b07d78746a124'
    r=list(map(json.loads,src.read_text().splitlines()))
    assert len(r)==384 and [v['scene']for v in r]==list(range(384))
    root=Path('results/confirm')
    root.mkdir(exist_ok=True)
    data=[int.from_bytes(encode(v['history']),'big')for v in r]
    files={'code.json':json.dumps(c,sort_keys=True).encode(),'full.bin':b''.join(i.to_bytes(2,'big')for i in data)}
    for k,v in c.items():
        files[k+'.bin']=bytes([8*v['codes'][x//8]+(x&7) for x in data])
    f=root/'writer.lock'
    if check:
        for k,b in files.items():assert (root/k).read_bytes()==b
        for k,v in json.loads(f.read_text())['hashes'].items():assert sha(Path(k))==v
    else:
        for k,b in files.items():
            with (root/k).open('xb')as o:o.write(b)
        paths=[root/k for k in files]+[src,Path('run/confirm_write.py')]
        with f.open('x')as o:json.dump(dict(t=time.time(),hashes={str(p):sha(p)for p in paths}),o,indent=2)
    print(sha(f))
if __name__=='__main__':write('--verify'in sys.argv)
