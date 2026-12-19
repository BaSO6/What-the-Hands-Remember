"""Post hoc nonuniform-weight check for the discrete sensor interface.
Every bit flips independently from remembered signs, with the same probability p.
All 16 worlds remain possible. The task still requires exact action recovery.
"""
import json,sys
from fractions import Fraction as F
from bellman import reach,action,WORLD,ROOT,members,solve,HERE,permutations,Counter
from collections import defaultdict

def run(p):
    values=defaultdict(list)
    first=None
    for old in range(8):
        n,d=p.numerator,p.denominator
        w=[n**bin((i^old)&7).count('1')*(d-n)**(3-bin((i^old)&7).count('1'))for i in range(16)]
        assert sum(w)==2*d**3
        for abc in permutations(range(3)):
            for t in range(4):
                table=solve(abc,t,False)[0]
                target=[action(world,abc,t)for world in WORLD]
                hist={};counts={}
                for m in reach(False):
                    hist[m]=Counter()
                    for i in members(m):hist[m][target[i]]+=w[i]
                    counts[m]=sum(hist[m].values())
                value={}
                for m,splits in reach(False).items():
                    if len(hist[m])==1:
                        value[m]=[0]*4
                        continue
                    purity={v:sum(F(sum(x*x for x in hist[c].values()),counts[c])for c in kids)for v,kids in splits.items()}
                    greedy=[v for v,x in purity.items()if x==max(purity.values())]
                    def q(j,v):return counts[m]+sum(value[c][j]for c in splits[v])
                    val=min(q(0,v)for v in splits)
                    lo=min(q(1,v)for v in greedy)
                    hi=max(q(2,v)for v in greedy)
                    # No cost under uniform prior for this tie break; p available for secondary optimization.
                    alt=min(q(3,v)for v in table[m][1])
                    assert val<=lo<=hi and val<=alt
                    value[m]=[val,lo,hi,alt]
                    if m==ROOT and first is None and min(q(0,v)for v in greedy)>val:
                        first=dict(old=[(old>>j)&1 for j in range(3)],abc=abc,task=t,
                                   best=[v for v in splits if q(0,v)==val],greedy=greedy,
                                   expected_after_first_with_optimal_continuation=[q(0,v)/counts[m]for v in splits],
                                   gini_after_first=[float(1-purity[v]/counts[m])for v in splits])
                values['records'].append([F(a,counts[ROOT])for a in value[ROOT]])
    x=values['records']
    avg=[sum(col)/len(col)for col in zip(*x)]
    return dict(p=float(p),cost=dict(zip(['oracle','best_gini_tie','worst_gini_tie','uniform_optimal_tie_with_p'],map(float,avg))),
                all_roots=len(x),gini_strictly_worse=sum(a<b for a,b,_,_ in x),
                gap_to_best_gini_percent=float(100*(1-avg[0]/avg[1])),
                first_counterexample=first)

if __name__=='__main__':
    s=[run(F(n,100))for n in (5,10,20,35,50)]
    assert s[-1]['gini_strictly_worse']==0
    path=HERE/'stress.json'
    data=json.dumps(s,indent=2)+'\n'
    if '--verify' in sys.argv:
        assert path.read_text()==data
    else:
        with path.open('x')as f:f.write(data)
    print(data)
