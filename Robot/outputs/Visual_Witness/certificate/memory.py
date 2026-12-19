"""Post hoc robustness of a memory-aware tie-break under unknown radial shifts.
Run on the discrete observation alphabet, independent of actual RGB scores.
"""
from itertools import accumulate
from functools import lru_cache
from fractions import Fraction as F
import json,sys
from bellman import HERE,ROOT,WORLD,reach,solve,members,permutations,Counter,action,size

@lru_cache(None)
def tables(abc,t,wide,old):
    bounds=solve(abc,t,wide)[0]
    labels=tuple(action(w,abc,t)for w in WORLD)
    depth={};fixed={};gini={};policy={};checks=0;changed=0
    hist={m:Counter(labels[i]for i in members(m))for m in reach(wide)}
    for m,splits in reach(wide).items():
        cost,opts=bounds[m]
        if not opts:
            depth[m]=fixed[m]=gini[m]=(0,0,0,0)
            policy[m]=None
            continue
        groups=Counter(bin((i^old)&7).count("1")for i in members(m))
        this=tuple(groups[k]for k in range(4))
        def vec(v,cache):return tuple(map(sum,zip(this,*(cache[n]for n in splits[v]))))
        # Among equally good uniform-prior roots, prefer the smallest total
        # path length in increasing Hamming distance order, then lowest id.
        depth[m],policy[m]=min((vec(v,depth),v)for v in opts)
        assert sum(depth[m])==cost
        for v in opts:
            other=vec(v,depth)
            assert all(a<=b for a,b in zip(accumulate(depth[m]),accumulate(other)))
            checks+=1
            changed+=int(other!=depth[m])
        def score(v):
            return sum(F(sum(x*x for x in hist[n].values()),size(n))for n in splits[v])
        best=max(map(score,splits))
        greedy=[v for v in splits if score(v)==best]
        gini[m]=min(vec(v,gini)for v in greedy)
        assert depth[m]==gini[m]
        fixed[m]=vec(min(greedy),fixed)
    return depth[ROOT],fixed[ROOT],policy,checks,changed

def choose(abc,t,old,possible,wide=False):
    """Pick the next zero-based camera or None for stop. old is (s0,s1,s2).
    possible uses world IDs s0+2*s1+4*s2+8*d consistent with acquired views.
    """
    old=sum(int(bit)<<j for j,bit in enumerate(old))
    mask=sum(1<<int(i)for i in set(possible))
    return tables(tuple(map(int,abc)),int(t),bool(wide),old)[2][mask]

def compute(wide):
    improved=[];nchecks=nstrict=0
    cases=[]
    for abc in permutations(range(3)):
        for t in range(4):
            for old in range(8):
                depth,fixed,policy,checks,changed=tables(abc,t,wide,old)
                nchecks+=checks;nstrict+=changed
                cases.append((depth,fixed))
                if depth!=fixed:
                    improved.append(dict(old=WORLD[old][:3],abc=abc,task=t,first=policy[ROOT],
                                         lengths_by_distance=depth,fixed_gini=fixed))
    totals=[tuple(map(sum,zip(*(c[j]for c in cases))))for j in (0,1)]
    def avg(p,v):
        return float(sum(p**k*(1-p)**(3-k)*v[k]for k in range(4))/(2*len(cases)))
    rates=[]
    for n in (0,5,10,20,35,50):
        p=F(n,100);one,two=(avg(p,v)for v in totals)
        rates.append(dict(flip_rate=float(p),memory=one,gini_id_tie=two,reduction_pct=100*(1-one/two)))
    return dict(contexts=len(cases),inequalities=nchecks,strict_inequalities=nstrict,
                changed_vs_fixed_gini=len(improved),cost_totals=totals,examples=improved,means=rates)
if __name__=='__main__':
    out={'wide'if wide else 'narrow':compute(wide)for wide in (False,True)}
    file=HERE/'memory.json'
    data=json.dumps(out,indent=2)+'\n'
    if '--verify'in sys.argv:assert file.read_text()==data
    else:
        with file.open('x')as f:f.write(data)
    for k,v in out.items():print(k,{a:b for a,b in v.items()if a!='examples'})
