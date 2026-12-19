"""Use only the prior and laws for planning. Only measured rows are passed to reconstruction."""
import numpy as np
from probe_rule import sensitivity
def covariance(cmd,scale,kind):
    x=cmd/np.array([.15,.15,.15,.06,.06,.06,2.])
    x-=x.mean(0)
    D=np.square(x[:,None]-x[None,:]).sum(2)
    r=np.median(D[D>1.e-15]) if (D>1.e-15).any() else 1.
    v=x/np.sqrt(r)
    dot=np.einsum('ij,kj->ik',v,v)
    if kind=='linear':return 1+dot+scale*np.eye(len(x))
    if kind=='rbf':return 1+np.exp(-D/(2*r*scale**2))+.0001*np.eye(len(x))
    if kind=='mix':return 1+dot+scale*(np.exp(-D/(2*r*.4**2))+.01*np.eye(len(x)))
    if kind=='matern':
        a=np.sqrt(3./r*D)/scale
        return 1+(1+a)*np.exp(-a)+.00001*np.eye(len(x))
    raise ValueError(kind)
def planner(d,z):
    y,g=sensitivity(d,z);best=y.argmin()
    contrast=(g-g[best]).reshape(len(y),len(z),-1)
    w=1./np.maximum(y-y.min()+.15*y,1.e-14)
    jac=(contrast*w[:,None,None]).transpose(1,0,2).reshape(len(z),-1)
    gram=np.einsum('ij,kj->ik',jac,jac)
    top=g[best].reshape(len(z),-1)
    return {'contrast':gram,'leader':np.einsum('ij,kj->ik',top,top),'trace':np.eye(len(z))}
def order(cmd,K,G,budget):
    # Greedy conditional variance reduction in linearized score contrasts.
    # A rank-one update of KG after conditioning on command i.
    C=K.copy()
    Z=np.einsum('ij,jk->ik',C,G)
    ix=[];blocked=np.zeros(len(cmd),bool)
    for _ in range(budget):
        var=C.diagonal().copy()
        gain=np.einsum('ij,ij->i',C,Z)/np.maximum(1.e-16,var)
        gain[blocked]=-np.inf
        j=gain.argmax()
        if blocked[j]:break
        ix.append(j)
        blocked|=(cmd==cmd[j]).all(1)
        v=C[:,j].copy()/np.sqrt(var[j])
        Z-=np.outer(v,Z[j]/np.sqrt(var[j]))
        C-=np.outer(v,v)
    return np.array(ix)
def update(cmd,K,z,ix,visible):
    assert len(ix)==len(visible)==len(np.unique(cmd[ix],axis=0))
    y=visible-z[ix]
    anchor=y.mean(0,keepdims=True);y=y-anchor
    w=np.linalg.solve(K[np.ix_(ix,ix)],y.reshape(len(ix),-1))
    pred=z+anchor+np.einsum('ij,jk->ik',K[:,ix],w).reshape(z.shape)
    for j,i in enumerate(ix):pred[np.all(cmd==cmd[i],axis=1)]=visible[j]
    return pred
def develop(cmd,d,z,choices,observe):
    out={}
    gram=planner(d,z)
    for kind,params in [('linear',[.0001,.01]),('mix',[.001,.03,.3]),('rbf',[.5,1.,2.]),('matern',[1.,4.])]:
        for scale in params:
            K=covariance(cmd,scale,kind)
            strategy={k:order(cmd,K,v,8)for k,v in gram.items()}
            for k in ('TopScoreGradient','Difference0.15'):strategy[k]=choices[k]
            for k,ix in strategy.items():
                out[f'{kind}_{scale}_{k}']=update(cmd,K,z,ix,observe(ix))
    return out
