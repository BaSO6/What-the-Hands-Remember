import numpy as np
from design import *
from itertools import product
from functools import lru_cache
# Depth vectors for possible policies. The choice can depend on the old bits, never on the hidden mask.
@lru_cache(None)
def vectors(a,t,w=ROOT):
    if not unresolved(w,a,t):return (tuple(0 for _ in ROOT),)
    z=set()
    for v in choices(w):
        gs=split(w,v)
        for subs in product(*(vectors(a,t,b)for b in gs.values())):
            row=[0]*16
            for b,vv in zip(gs.values(),subs):
                for i in b:row[i]=1+vv[i]
            z.add(tuple(row))
    return tuple(sorted(z))
if __name__=='__main__':
 for a in PERMS:
    for t in range(4):print(a,t,len(vectors(a,t)))
