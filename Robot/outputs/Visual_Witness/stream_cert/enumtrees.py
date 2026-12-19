"""Independent enumeration of all informative trees with earliest legal stopping.
Does not read or import the Bellman implementation. Each tree contributes one
vector of path lengths indexed by current signs, summed over both drift signs.
"""
from itertools import product
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
import math
# Work with plain tuples (left,center,right,drift), no solver's bitsets.
W=tuple(product((0,1),repeat=4))
def code(x):
    return x[0]+2*x[1]+4*x[2]

def labels(abc,t):
    out={}
    for x in W:
        i,j,k=map(x.__getitem__,abc)
        if t==0:s=0
        if t==1:s=1-i
        if t==2:s=1-k
        if t==3:s=2-2*(i^j)
        slot=abc[s]
        out[x]=(slot,x[slot])
    return out

def readings(x):
    l,m,r,d=x
    return l,m,r,(l-d,m-d),(m-d,r-d)

@lru_cache(None)
def split(group):
    views=[]
    for ix in range(5):
        observations=defaultdict(list)
        for x in group:observations[readings(x)[ix]].append(x)
        if len(observations)>1:
            views.append(tuple(map(tuple,observations.values())))
    return views

def all_vectors(abc,t,weights=None):
    # weights=None enumerates every informative tree; otherwise only those trees
    # following a one-step action Gini minimizer at every nonterminal node.
    y=labels(abc,t)
    @lru_cache(None)
    def vectors(group):
        if len({y[x]for x in group})==1:return 1,{(0,)*8}
        base=tuple(sum(code(x)==k for x in group)for k in range(8))
        views=split(group)
        if weights is not None:
            # Measure weighted disagreement of independent draws in each bucket.
            def disagreement(branches):
                return sum(F(sum(weights[code(x)]*weights[code(z)] for x,z in product(b,repeat=2)if y[x]!=y[z]),
                             sum(weights[code(x)]for x in b))for b in branches)
            risks=list(map(disagreement,views))
            views=[v for r,v in zip(risks,views)if r==min(risks)]
        numbers=0;values=set()
        for v in views:
            counts,options=zip(*(vectors(b)for b in v))
            numbers+=math.prod(counts)
            for chosen in product(*options):
                values.add(tuple(map(sum,zip(base,*chosen))))
        return numbers,values
    out=vectors(W)
    vectors.cache_clear()
    return out

def pareto(vecs):
    keep=[]
    for x in sorted(vecs,key=lambda v:(sum(v),v)):
        if not any(all(a<=b for a,b in zip(v,x))for v in keep):
            keep.append(x)
    return keep
