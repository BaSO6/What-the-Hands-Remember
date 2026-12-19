"""Exact action recovery certificate on a finite, uniformly weighted RGB code alphabet.
No simulator, pictures, model predictions, or branch outcomes are loaded.
"""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product, permutations
from pathlib import Path
from fractions import Fraction as F

# World id i=s0+2*s1+4*s2+8*d. These encodings are local to the certificate.
WORLD = tuple(tuple((i >> j) & 1 for j in range(4)) for i in range(16))
ROOT = (1<<16)-1
HERE=Path(__file__).parent

def read(w,v):
    if v<3: return w[v]
    return tuple(w[k]-w[3] for k in [(0,1),(1,2),(0,1,2)][v-3])

def action(w,abc,t):
    a,b,c=abc
    target=[a, a if w[a] else b, a if w[c] else b, c if w[a]==w[b] else a][t]
    return 2*target+w[target]

def members(m):
    return [i for i in range(16) if m>>i&1]

def size(m):
    return bin(m).count('1')

@lru_cache(None)
def reach(wide):
    blocks=[]
    for v in range(5+int(wide)):
        b=defaultdict(int)
        for i,w in enumerate(WORLD):
            b[read(w,v)] |= (1<<i)
        blocks.append(tuple(sorted(b.values())))
    d={}
    pending={ROOT}
    while pending:
        m=pending.pop()
        splits={}
        for v,B in enumerate(blocks):
            children=tuple(m&g for g in B if m&g)
            if len(children)>1:
                splits[v]=children
                pending.update(n for n in children if n not in d)
        d[m]=splits
    return {m:d[m] for m in sorted(d,key=lambda m:(size(m),m))}

METHODS=('stop','voi','stop_voi','voi_stop','pair','pred_uncertainty','stop_worst_tie','voi_worst_tie')
@lru_cache(None)
def solve(abc,t,wide):
    labels=tuple(action(w,abc,t) for w in WORLD)
    dist={m:Counter(labels[i] for i in members(m)) for m in reach(wide)}
    table={};methods={k:{} for k in METHODS}
    for m,splits in reach(wide).items():
        if len(dist[m])==1:
            table[m]=[0,[]]
            for k in methods:methods[k][m]=0
            continue
        def Q(v): return size(m)+sum(table[n][0] for n in splits[v])
        q={v:Q(v) for v in splits}
        cost=min(q.values())
        table[m]=[cost,[v for v in splits if q[v]==cost]]
        score={}
        for v,children in splits.items():
            stop=sum(size(n) for n in children if len(dist[n])==1)
            correct=sum(max(dist[n].values()) for n in children)
            residual=sum(size(n)**2-sum(f*f for f in dist[n].values()) for n in children)
            # Gini impurity of the action distribution after asking the next question.
            purity=sum(F(sum(f*f for f in dist[n].values()),size(n)) for n in children)
            score[v]=dict(stop=stop,voi=correct,stop_voi=(stop,correct),voi_stop=(correct,stop),pair=-residual,
                          pred_uncertainty=purity)
        for k,c in methods.items():
            def evaluate(v):return size(m)+sum(c[n] for n in splits[v])
            base=k.split('_worst')[0]
            v=max(splits,key=lambda v:(score[v][base], evaluate(v) if '_worst' in k else -v))
            c[m]=evaluate(v)
            assert c[m]>=cost
    return table,{k:c[ROOT] for k,c in methods.items()}

def opt(abc,t,wide=False):
    """Minimum expected paid frames for all-world action preservation."""
    return solve(tuple(map(int,abc)),int(t),bool(wide))[0][ROOT][0]/16

def cases():
    for wide in (False,True):
        for abc in permutations(range(3)):
            for t in range(4):
                table,c=solve(abc,t,wide)
                yield dict(wide=wide,abc=abc,t=t,frames=opt(abc,t,wide),
                           best_first=table[ROOT][1],heuristics={k:v/16 for k,v in c.items()},nodes=table)

def outputs():
    rows=list(cases())
    summary={}
    for wide in (False,True):
        desc={}
        for t in (0,1,2,3,None):
            rr=[r for r in rows if r['wide']==wide and t in (r['t'],None)]
            means={'min':sum(r['frames'] for r in rr)/len(rr)}
            means.update({k:sum(r['heuristics'][k] for r in rr)/len(rr)for k in METHODS})
            desc['all' if t is None else str(t)]=means
        summary['wide' if wide else 'narrow']=desc
    return {'root':ROOT,'cases':rows},{'means':summary,'cases':[{k:v for k,v in r.items() if k!='nodes'} for r in rows]}

if __name__=='__main__':
    import sys
    full,summary=outputs()
    for n,obj in [('certificate.json',full),('summary.json',summary)]:
        p=HERE/n
        data=json.dumps(obj,separators=(',',':'))+'\n'
        if '--verify' in sys.argv:
            assert p.read_text()==data
        else:
            with p.open('x') as f:f.write(data)
    for k,v in summary['means'].items():
        print(k,'nodes per task',len(reach(k=='wide')))
        for t,q in v.items():print(t,{m:round(x,6) for m,x in q.items()})
