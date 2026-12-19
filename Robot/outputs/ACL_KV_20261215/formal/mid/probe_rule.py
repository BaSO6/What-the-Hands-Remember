"""Select counterfactual probes by derivative of each candidate's estimated gap to the top choice."""
import numpy as np
from summary import norm
def sensitivity(d,z):
    y=z[:,None]-z[None,:]
    D=np.linalg.norm(y,axis=-1)
    mass=np.sqrt(np.maximum(0,-np.einsum('ni,nj,ijt->nt',d,d,D)))
    u=y/np.maximum(1.e-18,D[...,None])
    grad=-np.einsum('ni,nj,ijth->nith',d,d,u)/np.maximum(1.e-15,mass[:,None,:,None]*z.shape[1])
    return mass.mean(-1),grad
def choose(a,q,d,z,cnt,seed):
    y,g=sensitivity(d,z)
    out={}
    u,ix,which=np.unique(a,axis=0,return_index=True,return_inverse=True)
    which=which.reshape(-1)
    n=min(len(ix),cnt)
    def pick(tag,mass):
        w=np.bincount(which,weights=mass)
        out[tag]=ix[np.argsort(-w,kind='stable')[:n]]
    b=y.argmin()
    v=np.sqrt((g**2).sum((-1,-2)))
    h=np.sqrt(((g-g[b])**2).sum((-1,-2)))
    gap=y-y[b]
    pick('Native',q);pick('CandidateMean',(q[None]+d).mean(0))
    pick('AbsChange',abs(d).mean(0))
    pick('NormChange',(abs(d)/np.maximum(1.e-18,abs(d).sum(-1,keepdims=True))).mean(0))
    pick('AbsBest',abs(d[b]));pick('TopScoreGradient',v[b])
    order=np.argsort(y,kind='stable')
    pick('TopTwoChange',abs(d[b]-d[order[1]]))
    pick('TopTwoGradient',h[order[1]])
    pick('MeanGradient',v.mean(0))
    for frac in [.03,.15,1.]:
        w=h/np.maximum(1.e-12,(gap+frac*y)[:,None])
        pick('Difference'+str(frac),w.sum(0))
    # K-center baseline in predicted trajectory space starting at the highest native mass.
    f=z[ix].reshape(len(ix),-1)
    selected=np.zeros(len(f),dtype=bool)
    selected[np.bincount(which,weights=q).argmax()]=True
    while selected.sum()<n:
        far=np.linalg.norm(f[:,None]-f[selected][None],axis=-1).min(1)
        far[selected]=-1;selected[far.argmax()]=True
    out['KCenter']=ix[selected]
    out['Random']=np.random.default_rng(seed).choice(ix,size=n,replace=False)
    assert all(len(set(r))==n for r in out.values())
    return out
def corrected(cmd,prior,ix,observed):
    x=prior.reshape(len(cmd),-1)
    dist=np.linalg.norm(x[:,None]-x[ix],axis=2)
    w=1./np.maximum(1.e-10,dist);w/=w.sum(1,keepdims=True)
    values=observed.reshape(len(ix),-1)
    result=x+np.einsum('ij,jk->ik',w,values-x[ix])
    for j,i in enumerate(ix):result[np.all(cmd==cmd[i],axis=1)]=values[j]
    return result.reshape(-1,5,3)
def verify(d,z):
    y,g=sensitivity(d,z)
    assert np.allclose(norm(z,d),y)
    r=np.random.default_rng(652).normal(size=z.shape)
    # Repeated action rows have coupled perturbations.
    a,idx,k=np.unique(z.reshape(len(z),-1),return_index=True,return_inverse=True,axis=0)
    r=r[idx[k.reshape(-1)]]
    e=1.e-7
    chk=(norm(z+e*r,d)-norm(z-e*r,d))/(2*e)
    expected=np.einsum('nijk,ijk->n',g,r)
    assert np.allclose(chk,expected,atol=2.e-6,rtol=2.e-5),(chk,expected)
    return abs(chk-expected).max()
