"""Pack selection can read only the raw factors, top-prefix probe values and old calibration."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
names=['physical','KL','marginal','TV','axis']
def normalize(p):
    mass=p.sum(-1,keepdims=True)
    assert np.isfinite(p).all() and p.min()>0 and mass.min()>0
    return p/mass
def distances(x):
    return np.linalg.norm(x[:,None]-x[None,:],axis=-1)
def design(idx):
    x=idx.astype(float)
    x[:,:6]=(x[:,:6]-127)/127
    x[:,6]=np.where(x[:,6]<191,-1.,1.)
    i,j=np.triu_indices(7)
    return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]])
with np.load(root/'calibration.npz') as z:
    weights=np.linalg.lstsq(design(z['idx']),z['mm'].reshape(-1,15),rcond=None)[0]
def geometry(T):
    idx=np.clip(31999-T,0,254)
    x=np.einsum('ij,jk->ik',design(idx),weights).reshape(-1,5,3)
    a=idx.astype(float)
    a[:,:6]/=254.
    a[:,6]=(T[:,6]>=31809)
    G=np.column_stack([a[:,None]==np.unique(a) for a in T.T]).astype(float)
    return distances(x),distances(a[:,None,:]),G
def energy(u,D):
    sq=-np.einsum('bi,ijt,bj->bt',u,D,u)
    assert sq.min()>-1e-10
    return np.sqrt(sq.clip(0)).mean(-1)
def exposure(T,raw,k):
    """Rank prefixes without consulting any compressed outputs or test responses."""
    base=raw.prod(-1)
    mask=np.zeros_like(raw,dtype=bool)
    number=0
    for j in range(1,7):
        pref={}
        for i,row in enumerate(T):pref.setdefault(tuple(row[:j]),[]).append(i)
        order=sorted(pref,key=lambda r:(-base[pref[r]].sum(),r))
        for r in order[:k]:
            mask[pref[r],j]=True
            number+=1
    return mask,number
def predict(T,raw,mask,observed):
    # No invisible entries are passed in, and the root stays fixed.
    assert observed.ndim==2 and observed.shape[1]==mask.sum()
    f=np.broadcast_to(raw,(len(observed),*raw.shape)).copy()
    f[:,mask]=observed
    q=normalize(raw.prod(-1))
    h=normalize(f.prod(-1))
    D,A,G=geometry(T)
    marg=np.einsum('i,ij->j',q,G)
    full=np.einsum('bi,ij->bj',h,G)
    score=np.stack([energy(h-q,D),(q*np.log(q/h)).sum(1),
        (marg*np.log(marg/full)).sum(1)/7,abs(h-q).sum(1)*.5,
        energy(h-q,A)])
    assert np.isfinite(score).all()
    return score.argmin(1),score,h
def coverage(T,raw,mask,observed):
    """Computable TV envelope from the first unobserved prefix."""
    f=np.broadcast_to(raw,(len(observed),*raw.shape)).copy()
    f[:,mask]=observed
    mass=f.prod(-1)[:,mask[:,1:].all(1)].sum(1)
    unseen=np.zeros(len(f))
    frontier=set()
    for i,a in enumerate(T):
        for j in range(1,7):
            if not mask[i,j]:
                r=tuple(a[:j])
                if r not in frontier:unseen+=f[:,i,:j].prod(1)
                frontier.add(r)
                break
    assert np.all(mass+unseen<=1+1.e-12)
    return unseen/(mass+unseen)
