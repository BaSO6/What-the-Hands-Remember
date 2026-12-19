"""Exact oracle and range over Gini tie-breaks. Python standard library only.
No simulator, language model output, previous experiment scripts or labels required.
"""
from fractions import Fraction
from functools import lru_cache
from math import gcd
from operator import index

# s0 + 2 s1 + 4 s2 + 8 d.  The same displacement d is used for both pair frames.
ROOT=65535
S=tuple(tuple((i>>j)&1 for j in range(3))for i in range(16))

def _observation(i,v):
    if v<3:return S[i][v]
    first=v-3
    return S[i][first]-(i>>3), S[i][first+1]-(i>>3)

def _blocks(fn):
    b={}
    for i in range(16):
        label=fn(i)
        b[label]=b.get(label,0)|(1<<i)
    return tuple(b.values())

VIEWS=tuple(_blocks(lambda i:_observation(i,v)) for v in range(5))

def _action(i,roles,t):
    a,b,c=roles
    slots=S[i]
    j=(a, a if slots[a] else b, a if slots[c] else b, c if slots[a]==slots[b] else a)[t]
    return j,slots[j]

def _graph():
    todo={ROOT};graph={}
    while todo:
        m=todo.pop()
        children={}
        for v,view in enumerate(VIEWS):
            rows=tuple(m&x for x in view if m&x)
            if len(rows)>1:
                children[v]=rows
                todo.update(y for y in rows if y not in graph)
        graph[m]=children
    return {m: graph[m] for m in sorted(graph)} # proper subsets have smaller bitsets

GRAPH=_graph()
@lru_cache(None)
def _partitions(abc,t):
    a=_blocks(lambda i:_action(i,abc,t))
    return {m:tuple(m&x for x in a if m&x) for m in GRAPH}

def _weights(p):
    # Inputs can be probabilities or counts. Fraction(str(x)) preserves the
    # exact decimal supplied; use integer counts to avoid round-trip noise.
    a=tuple(Fraction(str(x)) for x in p)
    if len(a)!=8 or min(a)<=0:
        raise ValueError('Expected eight strictly positive weights on masks 0..7')
    scale=1
    for q in a:scale=scale*q.denominator//gcd(scale,q.denominator)
    n=tuple(q.numerator*(scale//q.denominator)for q in a)
    d=gcd(*n)
    return tuple(x//d for x in n)

@lru_cache(512)
def _mass(old,p):
    bitmass={0:0}
    def get(mask):
        if mask not in bitmass:
            x=mask&-mask
            bitmass[mask]=get(mask^x)+p[((x.bit_length()-1)&7)^old]
        return bitmass[mask]
    for mask in GRAPH:get(mask)
    return bitmass

def _solve(abc,t,old,p,return_policy=False):
    # The three columns record weighted path lengths of the best tree,
    # and the best and worst Gini trees. Only branch masses are needed.
    groups=_partitions(abc,t)
    pre=_mass(old,p)
    def mass(mask):
        if mask in pre:return pre[mask]
        return sum(p[(i&7)^old] for i in range(16) if mask>>i&1)
    purity={};total={};policy={}
    for m,split in GRAPH.items():
        sub=groups[m];w=pre[m]
        if len(sub)==1:
            total[m]=(0,0,0)
            purity[m]=Fraction(w)
            if return_policy:policy[m]=(None,None,None)
            continue
        purity[m]=Fraction(sum(mass(a)**2 for a in sub),w)
        scores={v:sum(purity[g]for g in B) for v,B in split.items()}
        peak=max(scores.values())
        top=tuple(v for v,u in scores.items() if u==peak)
        def q(v,k):return w+sum(total[g][k]for g in split[v])
        x=min((q(v,0),v)for v in split)
        y=min((q(v,1),v)for v in top)
        z=max((q(v,2),v)for v in top)
        total[m]=(x[0],y[0],z[0])
        assert x[0]<=y[0]<=z[0]
        if return_policy:policy[m]=(x[1],y[1],z[1])
    assert pre[ROOT]==2*sum(p)
    result=tuple(Fraction(v,pre[ROOT])for v in total[ROOT])
    return (result,policy) if return_policy else result

@lru_cache(16384)
def _cached(abc,t,old,p):
    return _solve(abc,t,old,p)

def exact(abc,t,old,p):
    """Like costs(), returning exact Fraction numbers."""
    abc=tuple(index(j)for j in abc)
    t=index(t);old=index(old)
    if sorted(abc)!=[0,1,2] or not (0<=t<4 and 0<=old<8):
        raise ValueError('abc must be a permutation of 0..2, t in 0..3, old in 0..7')
    return _cached(abc,t,old,_weights(p))

def costs(abc,t,old,p):
    """Return (optimal, gini_best, gini_worst) expected frames as floats.

    old=s0+2*s1+4*s2 in remembered slot order. p[m]>0 is the relative
    probability of XOR perturbation mask m. All policies must reproduce
    the conditioned hard rule's action on all 16 worlds. Each has access to p.
    The last two columns vary all Gini-maximizing tie choices recursively.
    """
    return tuple(map(float,exact(abc,t,old,p)))
