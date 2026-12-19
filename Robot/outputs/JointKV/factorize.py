"""Hold all off-grid commands fixed. Factorize the grid-conditional joint.
Exact rational arithmetic using the recorded decimal masses. No model imports.
"""
import csv
from fractions import Fraction
from itertools import combinations
from collections import defaultdict
from pathlib import Path
import argparse

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def save(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def marginal(T,p,idx):
    m=defaultdict(Fraction)
    for t,v in zip(T,p):m[tuple(t[i] for i in idx)]+=v
    return m

def run(path,out):
    ax='x y z rx ry rz g'.split()
    r=read(path/'scores.csv')
    T=[tuple(int(x[k]) for k in ax) for x in r]
    assert len(T)==len(set(T))==288 and [len(set(col)) for col in zip(*T)]==[1,1,1,2,12,6,2]
    assert [int(x['id']) for x in r]==list(range(288)) and all(float(x['omitted_upper'])==0 for x in r)
    p=[Fraction(x['p']) for x in r]; M=sum(p)
    h={(int(x['ms']),int(x['id'])):int(x['mug']) for x in read(path/'physics.csv')}
    assert len(h)==1440
    modes={'product':[[i] for i in range(3,7)]}
    for i in range(3,7):modes['separate_'+ax[i]]=[[i],[j for j in range(3,7) if j!=i]]
    for i in (4,5,6):modes['rx_'+ax[i]]=[[3,i],[j for j in (4,5,6) if j!=i]]
    summary=[];raw=[dict(id=i,p=float(v)) for i,v in enumerate(p)]
    for label,blocks in modes.items():
        q=[M]*len(T)
        for idx in blocks:
            w=marginal(T,p,idx)
            q=[v*w[tuple(t[k] for k in idx)]/M for v,t in zip(q,T)]
        assert sum(q)==M and min(q)>=0
        assert all(marginal(T,p,[i])==marginal(T,q,[i]) for i in range(7))
        for x,v in zip(raw,q):x[label]=float(v)
        for ms in range(50,251,50):
            e=[i for i in range(288) if h[ms,i]]
            a=sum(p[i] for i in e); b=sum(q[i] for i in e)
            summary.append(dict(replacement=label,ms=ms,mass=float(M),prior=float(a),new=float(b),
                                delta=float(b-a),conditional_prior=float(a/M),conditional_new=float(b/M),
                                marginal_residual=0,TV=float(sum(abs(v-w) for v,w in zip(q,p))/2)))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'factorization.csv',summary)
    save(out/'replacements.csv',raw)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    run(Path(__file__).parent/'high',ap.parse_args().out)
