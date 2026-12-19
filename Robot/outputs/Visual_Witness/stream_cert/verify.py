"""Compare the planner against exact weighted sums of independently enumerated paths."""
from pathlib import Path
from itertools import permutations
from collections import Counter
from fractions import Fraction as F
import json,sys
if __package__:
    from .enumtrees import all_vectors,pareto
    from .oracle import exact,costs
else:
    from enumtrees import all_vectors,pareto
    from oracle import exact,costs

def check():
    assert __debug__
    sets={
        'uniform':[1]*8,
        'iid_10pct':[729,81,81,9,81,9,9,1],
        'joint':[2,3,4,6,15,1,6,9],
        'one_axis':[1,29,1,1,1,1,1,1],
        'mirror':[41,1,1,1,1,1,1,47],
        'near_zero':[10000000,1,1,3,2,1,4,3],
    }
    rows=[];means={k:[]for k in sets};hist=Counter()
    for abc in permutations(range(3)):
        for t in range(4):
            n,vec=all_vectors(abc,t)
            minimal=pareto(vec)
            hist[len(minimal)]+=1
            rows.append(dict(abc=abc,t=t,trees=n,distinct_depths=len(vec),minimal=minimal))
            for name,p in sets.items():
                for old in range(8):
                    weights=[p[i^old]for i in range(8)]
                    def score(v):
                        return F(sum(a*b for a,b in zip(v,weights)),2*sum(weights))
                    n_gini,greedy=all_vectors(abc,t,weights)
                    assert 1<=n_gini<=n and greedy.issubset(vec)
                    direct=min(map(score,vec))
                    assert direct==min(map(score,minimal))
                    mn,mx=min(map(score,greedy)),max(map(score,greedy))
                    got=exact(abc,t,old,p)
                    assert got==(direct,mn,mx),(name,old,abc,t,got,direct,mn,mx)
                    assert tuple(map(float,got))==costs(abc,t,old,iter(p))
                    a,b,c=abc
                    def prob(fn):
                        return F(sum(w for i,w in enumerate(weights)if fn((i>>a)&1,(i>>b)&1,(i>>c)&1)),sum(weights))
                    if t==0:assert direct==1
                    if t==1:
                        f=prob(lambda x,y,z:x==0)
                        g=prob(lambda x,y,z:x==y)/2
                        assert direct==(1+min(f,g)if abs(a-b)==1 else 1+f)
                    if t==3:
                        assert direct==(1+prob(lambda x,y,z:x==y)if abs(a-b)==1 else 2+prob(lambda x,y,z:x==y==z)/2)
                    means[name].append(got)
    summary={}
    for k,a in means.items():
        summary[k]=dict(weights=sets[k],averages=[float(sum(j)/len(j))for j in zip(*a)],
                        roots=len(a),strict_gap=sum(x<y for x,y,z in a),ties_matter=sum(y<z for x,y,z in a))
    return dict(total_trees=sum(row['trees']for row in rows),
                pareto_sizes={str(k):v for k,v in sorted(hist.items())},tests=summary,cases=rows)

if __name__=='__main__':
    x=check()
    s=json.dumps(x,indent=2)+'\n'
    f=Path(__file__).with_name('enumeration.json')
    if '--save'in sys.argv:
        with f.open('x')as stream:stream.write(s)
    else:
        assert f.read_text()==s
    print(json.dumps({k:v for k,v in x.items() if k!='cases'},indent=1))
