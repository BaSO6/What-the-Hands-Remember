"""Only the evaluation harness knows the changing mask generator."""
import numpy as np
FAMILIES=['uniform','dominant','twoModes','sparse','diffuse','independent','oneSwitch','threeSwitch']
def experiment(j):
    r=np.random.default_rng([20261219,754,j])
    i=r.permutation(256); t=r.permutation(np.arange(256)%4)
    q=r.permutation(np.tile(np.arange(48),6)[:240].tolist()+r.permutation(48)[:16].tolist())
    fam=FAMILIES[j%8]
    if fam=='uniform':p=np.ones(8)/8
    elif fam=='dominant':p=.9*np.eye(8)[r.integers(8)]+.1/8
    elif fam=='twoModes':p=.45*np.eye(8)[r.choice(8,2,replace=False)].sum(0)+.1/8
    elif fam in ['sparse','diffuse']:p=.97*r.dirichlet(np.full(8,.2 if fam=='sparse'else 3.))+.03/8
    elif fam=='independent':
        z=r.uniform(.03,.97,3)
        p=np.prod(np.where((np.arange(8)[:,None]>>np.arange(3))%2,z,1-z),1)
    else:
        n=2 if fam=='oneSwitch'else 4
        points=np.arange(1,n)*int(256/n)+r.integers(-20,21,n-1)
        p=.9*np.eye(8)[r.choice(8,n,replace=False)[np.searchsorted(points,np.arange(256),side='right')]]+.1/8
    p=np.broadcast_to(p,(256,8))
    k=(r.random(256)[:,None]>p.cumsum(1)).sum(1)
    d=r.integers(2,size=256)
    return i,t,q,k,d,p
