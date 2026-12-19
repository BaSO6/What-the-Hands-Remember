"""Independent all-prior comparison and numerical tests versus stream/planning.py.
No simulation, endpoint, measured test, or language files are used.
"""
import sys,json,random
from pathlib import Path
from itertools import permutations
from collections import Counter
from fractions import Fraction as F
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'run'),str(HERE.parent/'stream'),str(HERE)]
from enumtrees import all_vectors,pareto
from oracle import costs
from planning import index,truth,greedy
def main():
    seed=501762
    rng=random.Random(seed)
    priors=[]
    for _ in range(24):
        priors.append([rng.randint(1,4096)for i in range(8)])
        priors.append([rng.randint(1,100)*2**rng.randint(0,13)for i in range(8)])
    priors.extend([[1]*8,[729,81,81,9,81,9,9,1],[1,1,1,1,1,1,1,16000],
                   [17,2,1,1,1,1,2,17]])
    totals=Counter();gap=0.;greedygap=0.
    for abc in permutations(range(3)):
        for t in range(4):
            _,vs=all_vectors(abc,t)
            own=pareto(vs)
            # The stream implementation prunes at sixteen dimensions. Pair
            # both drift branches, then prune again in eight dimensions.
            paired=2*index(abc,t)[1]
            assert (paired==np.rint(paired)).all()
            other=pareto(set(tuple(map(int,z))for z in paired))
            assert set(own)==set(other),(abc,t,own,other)
            totals['identical_frontiers']+=1
            totals['nondominated_vectors']+=len(own)
            for old in range(8):
                for j,p in enumerate(priors):
                    f=np.array(p,dtype=float)/sum(p)
                    value=truth(abc,t,old,f)
                    ref=F(min(sum(row[i]*p[i^old] for i in range(8))for row in own),2*sum(p))
                    err=abs(value-float(ref))
                    gap=max(gap,err)
                    assert err<1e-12,(abc,t,old,j,ref,value)
                    totals['truth_calls']+=1
                    if j in (0,2,4,6,8,10,48,49,50,51):
                        v,y,z=costs(abc,t,old,p)
                        assert v==float(ref)
                        g=greedy(abc,t,old,f,'gini')
                        delta=max(0.,y-g,g-z)
                        greedygap=max(greedygap,delta)
                        assert delta<1e-12,(abc,t,old,j,y,g,z)
                        totals['gini_calls']+=1
    print('maximum absolute numerical gaps',gap,greedygap)
    return dict(seed=seed,distribution_count=len(priors),positive_random_priors=48,
                deterministic_priors=4,absolute_tolerance=1e-12,checks=dict(totals))
if __name__=='__main__':
    assert __debug__
    s=json.dumps(main(),indent=2)+'\n'
    f=HERE/'crosscheck.json'
    if '--save'in sys.argv:
        with f.open('x')as stream:stream.write(s)
    else:assert f.read_text()==s
    print(s,end='')
