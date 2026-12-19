"""Physical and optical support and decision target. No question labels or simulation imports."""
from functools import lru_cache
from itertools import permutations,product
from collections import Counter
PERMS=tuple(permutations(range(3)))
ROOT=tuple(range(16))
VIEWS=('cup 1','cup 2','cup 3','pair 12','pair 23','wide')
def s(i):return tuple((i>>j)&1 for j in range(3))
def obs(i,v):
    if v<3:return (s(i)[v],)
    return tuple(s(i)[k]-(i>>3) for k in ((0,1),(1,2),(0,1,2))[v-3])
def action(i,abc,t):
    a,b,c=abc;z=s(i)
    target=(a,a if z[a] else b,a if z[c] else b,c if z[a]==z[b] else a)[t]
    return 2*target+z[target]
@lru_cache(None)
def split(w,v):
    b={}
    for i in w:b.setdefault(obs(i,v),[]).append(i)
    return {key:tuple(g) for key,g in b.items()}
@lru_cache(None)
def options(w,wide=False):
    return tuple(v for v in range(5+int(wide))if len(split(w,v))>=2)
@lru_cache(None)
def outcomes(w,abc,t):
    return Counter(action(i,abc,t)for i in w)
@lru_cache(None)
def unresolved(w,abc,t):
    return len(outcomes(w,abc,t))>1
@lru_cache(None)
def step(w,abc,t,v):
    b=split(w,v)
    left=sum(len(g)for g in b.values()if unresolved(g,abc,t))
    correct=sum(max(outcomes(g,abc,t).values())for g in b.values())
    waste=sum(len(g)**2 for g in b.values())
    conflict=sum(len(g)**2-sum(n*n for n in outcomes(g,abc,t).values())for g in b.values())//2
    return left,correct,waste,conflict
def nodes(abc,t,wide=False):
    seen=set()
    def visit(w):
        if w in seen or not unresolved(w,abc,t):return
        seen.add(w)
        for v in options(w,wide):
            for b in split(w,v).values():visit(b)
    visit(ROOT)
    return sorted(seen,key=lambda w:(-len(w),w))
def choices(w,wide=False):
    # Never ask an observation that can only resolve camera bias once cup signs are certain.
    return options(w,wide)
