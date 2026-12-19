"""All frame-minimal candidates and an immediate-purity selector. Only the posterior is an input."""
from design import *
from functools import lru_cache
from itertools import product
import numpy as np
@lru_cache(None)
def trees(abc,t,w=ROOT):
    # Rows store the view at every depth, using base 7 and 1-based camera codes.
    if not unresolved(w,abc,t):return ((0,)*16,)
    x={}
    for v in options(w):
        gs=split(w,v)
        for z in product(*(trees(abc,t,g)for g in gs.values())):
            route=[0]*16
            for g,branch in zip(gs.values(),z):
                for i in g:route[i]=1+v+7*branch[i]
            depth=tuple(0 if r==0 else 1+int(r>=7)+int(r>=49)+int(r>=343)+int(r>=2401)for r in route)
            x.setdefault(depth,tuple(route))
    return tuple(x.values())
@lru_cache(None)
def arrays(abc,t):
    path=np.array(trees(abc,t))
    cost=sum((path>=7**j).astype(int)for j in range(5))
    keep=~(np.all(cost[:,None,:]>=cost[None,:,:],2)&np.any(cost[:,None,:]>cost[None,:,:],2)).any(1)
    assert (cost<=5).all()
    return path[keep],cost[keep]
@lru_cache(None)
def groups(abc,t,w):
    p=[]
    for v in options(w):
        children=list(split(w,v).values())
        for g in children:
            group=tuple(tuple(i for i in g if action(i,abc,t)==a)for a in outcomes(g,abc,t))
            p.append((v,g,group))
    return tuple(p)
def best(w,abc,t,q,metric):
    vals={v:0.0 for v in options(w)}
    for v,g,group in groups(abc,t,w):
        u=[sum(q[i]for i in c)for c in group]
        if metric=='gini':vals[v]+=sum(x*x for x in u)/sum(u)
        elif metric=='stop':vals[v]+=sum(u)*int(len(u)==1)
        elif metric=='voi':vals[v]+=max(u)
        else:raise ValueError(metric)
    return max(vals,key=lambda j:round(vals[j],12))
@lru_cache(None)
def index(abc,t):
    paths,cost=arrays(abc,t)
    return paths,(cost[:,:8]+cost[:,8:])*.5
def truth(abc,t,old,p):
    return (index(abc,t)[1]@np.asarray(p)[np.arange(8)^old]).min()
def greedy(abc,t,old,p,metric):
    q=np.asarray(p)[np.arange(8)^old].tolist()*2
    def rec(w):
        if not unresolved(w,abc,t):return 0.
        v=best(w,abc,t,q,metric)
        return sum(q[i]for i in w)/2+sum(rec(g) for g in split(w,v).values())
    return rec(ROOT)
if __name__=='__main__':
 for name,p in [('uniform',np.ones(8)/8),('dominant',np.eye(8)[2]*.9+.1/8),('diffuse',np.array([.25,.07,.07,.1,.05,.11,.24,.11])),('dual',(np.eye(8)[0]+np.eye(8)[7])*.45+.1/8)]:
    q=np.mean([[truth(a,t,o,p)]+[greedy(a,t,o,p,m)for m in ('gini','stop','voi')]for a in PERMS for t in range(4)for o in range(8)],0)
    print(name,q,1-q[0]/q)
