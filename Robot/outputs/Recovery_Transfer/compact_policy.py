"""One joint prediction for three grip profiles at each of three nearby positions.

Only public action IDs and the archived FP16 response table enter the predictor.
Probes & trees are deterministic. Auxiliary training targets use just the same
2,700 terminal binary outcomes as the original model. They affect tree splits
but are not required to choose a grip at deployment.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor as ET
from action_model import geometry,POS,D,SEED

def positions(h):
    r=geometry(h)[-1]+4
    order=np.argsort(POS)
    rank=np.argsort(np.abs(r[:,None]-POS[order]),axis=1,kind='stable')
    p=order[np.sort(rank[:,:3],axis=1)]
    assert (np.diff(POS[p],axis=1)==20).all()
    return p

def indices(h):
    return positions(h)[:,:,None]+np.array([0,5,10])[None,None,:]

def features(h,I=True):
    a,x,k,r=geometry(h)
    uv=x[:,0,0,8:10]
    v=np.tan(np.deg2rad(21.5))
    dep=.397/(.573576436-(.5-uv[:,1])*2*v*.819152044)
    depx=np.round(1000*(.98-dep*(.819152044+(.5-uv[:,1])*2*v*.573576436)-.46),7)
    d=POS[positions(h)]
    e=(r[:,None]+4.-d)
    t=D[a[:,1]]
    fixed=lambda u:np.broadcast_to(u,e.shape)
    depth=fixed(depx[:,None])-2.
    b=[e,abs(e),abs(e+4),abs(e+8),abs(e-10),abs(e+14),depth,abs(depth),
       fixed((r+4.)[:,None]),fixed((r+4.-t)[:,None]),d,d-t[:,None],d==t[:,None],d==0]
    if not I:return np.stack(b,-1)
    dist=d[:,:,None]-D[a][:,None,:]
    f=x[:,:,:,4:6];c=f.min(3);peak=f.max(3)
    rise=1000*(x[:,:,0:1,9]-x[:,:,:,9])
    u=1000*(x[:,:,:,8]-x[:,:,0:1,8])
    gap=x[:,:,:,3]*1000
    good=((c[:,:,9]>.2)&(rise[:,:,9]>80)).astype(float)
    near=abs(dist).argmin(2)
    same=lambda z:np.where(dist==0,z[:,None,:],-10.).max(2)
    b+=[same(z) for z in [good,c[:,:,9],rise[:,:,9],gap[:,:,9],abs(rise[:,:,8]-rise[:,:,9])]]
    b+=[np.min(abs(dist)+(1-good[:,None,:])*80,axis=2),same(good)-good.max(1)[:,None]]
    signals=[good,rise[:,:,9],gap[:,:,9],c[:,:,9],abs(rise[:,:,8]-rise[:,:,9]),
       rise[:,:,9]-rise[:,:,5],abs(u[:,:,8]-u[:,:,9]),c.max(2),peak.max(2),
       gap[:,:,3],gap[:,:,4],c[:,:,3],c[:,:,4],peak[:,:,4],f[:,:,3,1]-f[:,:,3,0],
       u[:,:,3],rise[:,:,3],rise[:,:,4],u[:,:,4],gap[:,:,3]-gap[:,:,4],
       c[:,:,4]-c[:,:,3],gap[:,:,4]-gap[:,:,9]]
    for z in signals:b.extend([z[np.arange(len(r))[:,None],near],fixed(z[:,0:1]),fixed(z[:,3:4])])
    assert len(b)==87
    return np.stack(b,-1)

def labels(h,y,W='conflict',A=True,auxiliary=True):
    n=len(y)
    z=y.astype(float)[np.arange(n)[:,None,None],indices(h)]
    if not auxiliary:return z
    if W=='off':c=z
    else:
        assert W in ('conflict','nearby')
        j=z.reshape(n,-1)
        r=geometry(h)[-1]+4-POS[positions(h)[:,1]]
        ok=j.any(1)
        ker=np.exp(-.5*((r[:,None]-r[None,:])/10.)**2)
        ker*=ok[:,None]&ok[None,:]&(~np.eye(n,dtype=bool))
        if W=='conflict':ker*=j@j.T==0
        ker=ker/np.maximum(1e-10,ker.sum(1)[:,None])
        c=np.round(z-(ker@j).reshape(z.shape),6)
    # Remove common profile difficulty. Each contrast holds the grip fixed
    # and averages the change over the three alternative position indices.
    if A:c=c-c.mean(1)[:,None,:]
    c=np.rint(c*4096.)/4096.  # exact dyadic targets on both machines
    return np.concatenate((z,c),axis=2)

class Compact:
    def __init__(self,W='conflict',I=True,A=True,auxiliary=True,seed=SEED):
        self.W=W;self.I=I;self.A=A;self.auxiliary=auxiliary;self.seed=seed
    def fit(self,t,y):
        n=3*len(y)
        X=features(t,self.I).reshape(n,-1)
        Y=labels(t,y,self.W,self.A,self.auxiliary).reshape(n,-1)
        self.model=ET(n_estimators=54,min_samples_leaf=3,max_features=.55,
                      random_state=self.seed,n_jobs=1).fit(X,Y)
        return self
    def score(self,h):
        n=len(h[0])
        X=features(h,self.I).reshape(n*3,-1)
        pred=self.model.predict(X).reshape(n,3,-1)[:,:,:3]
        scores=np.full((n,15),-1.)
        scores[np.arange(n)[:,None,None],indices(h)]=pred
        return scores
    def choose(self,h):
        return self.score(h).argmax(1)
