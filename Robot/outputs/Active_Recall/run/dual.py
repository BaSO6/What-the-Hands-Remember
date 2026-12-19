"""Independent upper bound via a recursive search over the 8 original masks.
No candidate actions, priors, paths or arrays from the planner are imported.
"""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from collections import Counter
import json,numpy as np
from seal import stream
@lru_cache(None)
def optimum(rows):
    # Each tuple consists of sign code, 0/1 rewards at the six actions, probability in tenths.
    # Scaled utility = 50 * (success - .2 * reads).
    value=max(5*sum(w*r[a] for s,r,w in rows)for a in range(6))
    for j in range(3):
        p=tuple(q for q in rows if (q[0]>>j)&1)
        n=tuple(q for q in rows if not (q[0]>>j)&1)
        if p and n:
            value=max(value,optimum(p)+optimum(n)-sum(q[2]for q in rows))
    return value
def main():
    z=Path('extension')
    e=np.load(z/'phys/endpoints.npy')
    signs=np.load(z/'phys/sensors.npy')>0
    rules=[x['rule'] for x in json.loads((z/'key.json').read_text())]
    weight=0;num=0
    for i,(orders,s0) in enumerate(stream(z/'history.bin')):
        if i<64: continue
        m=Counter()
        for k,w in enumerate((5,3,2)):
            flip=sum(2**j for j in orders[0][:k] if s0[j])
            m[flip]+=w
        for rule in rules:
            l,r,a,b=(orders[k//3][k%3]for k in rule)
            if l!=r:a,b=b,a
            if a==b:b=next(k for k in orders[0] if k!=a)
            c=3-a-b
            rows=[[]for _ in range(4)]
            for mask,w in m.items():
                s=signs[i,mask]
                bit=sum(2**j for j in range(3)if s[j])
                for t,target in enumerate((a,a if s[a]else b,a if s[c]else b,c if s[a]==s[b]else a)):
                    rows[t].append((bit,tuple(e[i,mask,:,target].tolist()),w))
            for row in rows:
                weight+=optimum(tuple(row));num+=1
    assert num==192*72*4
    val=F(weight,50*num)
    print('Exact E[successful lift - 0.2 * local reads] upper bound',val,float(val))
    a=json.loads((z/'report.json').read_text())['gemma']['summary']['fit_prompt']
    u=json.loads((z/'oracle.json').read_text())['comparisons']['gemma']['fit_prompt']
    half=a['reads']/2
    cap=float(val)+.2*half
    need=(a['success']-float(val))/.2
    assert abs(u['ceiling']-cap)<1e-11 and abs(u['min_cost']-need)<1e-11
    assert cap<a['success']
    print('Gemma fit_prompt', 'target',a['success'],'half limit',half,'ceiling',cap,'cost lower bound',need)
    print('Independent recursion over masks agrees with the aggregate frontier.')
if __name__=='__main__': main()
