import numpy as np
cost=np.array([19,35,51,67,83,99,115,131,257])
def generate(x,y,i):
    x,y=x.astype(int),y.astype(int)
    d=cost[y]-cost[x]
    assert d.sum()==0
    rng=np.random.default_rng(27182+i)
    pairs=[]
    for value in sorted(set(abs(d))-{0}):
        a=rng.permutation(np.flatnonzero(d==value))
        b=rng.permutation(np.flatnonzero(d==-value))
        pairs.extend(zip(a,b))
    groups=np.full(len(x),-1,int)
    for j,k in enumerate(rng.permutation(len(pairs))):
        groups[list(pairs[k])]=j%4
    groups[(groups<0)&(d!=0)]=3
    maps=np.array([np.where((groups>=0)&((m>>groups.clip(0))&1).astype(bool),y,x) for m in range(16)])
    assert np.array_equal(maps[0],x) and np.array_equal(maps[-1],y)
    assert len(np.unique(maps,axis=0))==16 and np.all(cost[maps].sum(1)==cost[x].sum())
    return maps
