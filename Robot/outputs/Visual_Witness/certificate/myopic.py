"""One-frame Gini selection with memory-based tie breaks, independent of the planner.
World ID = s0 + 2*s1 + 4*s2 + 8*d. View IDs are zero-based. None means stop.
No transition probabilities or labels from simulation used in choose().
"""
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import permutations
import json,sys
from pathlib import Path

def target(i,abc,t):
    x,y,z=[(i>>j)&1 for j in abc]
    idx=(0,1-x,1-z,2*int(x==y))[t]
    return (abc[idx],(x,y,z)[idx])

def sensor(i,v):
    if v<3:return (i>>v)&1
    return tuple(((i>>k)&1)-(i>>3) for k in ((0,1),(1,2),(0,1,2))[v-3])

@lru_cache(None)
def scores(abc,t,I,wide):
    labels={i:target(i,abc,t)for i in I}
    if len(set(labels.values()))<=1:return ()
    result=[]
    for v in range(5+int(wide)):
        children=defaultdict(list)
        for i in I:children[sensor(i,v)].append(i)
        if len(children)==1:continue
        purity=Fraction(0)
        done=[]
        for child in children.values():
            n=Counter(labels[i] for i in child)
            purity+=Fraction(sum(x*x for x in n.values()),len(child))
            if len(n)==1:done.extend(child)
        result.append((v,purity,tuple(done)))
    return tuple(result)

def choose(abc,t,old,possible,wide=False):
    I=tuple(sorted(map(int,possible)))
    if not I: raise ValueError('No consistent hypothesis.')
    block=scores(tuple(map(int,abc)),int(t),I,bool(wide))
    if not block:return None
    previous=sum(int(s)<<j for j,s in enumerate(old))
    def key(row):
        view,purity,done=row
        distances=Counter(bin((i^previous)&7).count('1') for i in done)
        return (purity,tuple(distances[k]for k in range(4)),-view)
    return max(block,key=key)[0]

if __name__=='__main__':
    from memory import choose as recursive
    from bellman import WORLD,reach,members
    out={}
    for wide in (False,True):
        count=Counter()
        for abc in permutations(range(3)):
            for t in range(4):
                for old in range(8):
                    for m in reach(wide):
                        args=(abc,t,WORLD[old][:3],members(m),wide)
                        v=choose(*args)
                        q=recursive(*args)
                        count['nodes']+=1
                        count['stop' if v is None else 'query']+=1
                        count['mismatch']+=int(v!=q)
                        assert v==q,(args,v,q)
        out['wide' if wide else 'narrow']=dict(count)
    data=json.dumps(out,indent=2)+'\n'
    p=Path(__file__).with_suffix('.json')
    if '--verify'in sys.argv:assert p.read_text()==data
    else:
        with p.open('x')as f:f.write(data)
    print(data)
