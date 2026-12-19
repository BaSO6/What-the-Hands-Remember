"""Blind action-relative inversion & controlled witness comparisons.

Input consists solely of the action IDs and measured response histories. Training
accepts one 15-column outcome table. No evaluator, scene IDs, pose truth, physical
simulator or file access is used in this module.
"""
from itertools import product
import numpy as np
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor

POS = np.array([0, -40, -20, 20, 40])
D = POS[np.arange(15) % 5]
G = np.arange(15)//5
SEED = 62190823


def canonical(h):
    """Group by physical probe, including each complete record, before arithmetic."""
    actions, x = h
    j = np.argsort(actions,axis=1)
    a = np.take_along_axis(actions,j,axis=1)
    assert (a[:,0]==0).all() and ((a[:,1]>0)&(a[:,1]<5)).all()
    assert (a[:,2]==a[:,1]+5).all() and (a[:,3]==a[:,1]+10).all()
    return a, x[np.arange(len(x))[:,None],j]


def geometry(h):
    a,x = canonical(h)
    slot = np.arange(len(a))%3 - 1
    # From the initial historical RGB centroid to the commanded grasp plane.
    uv = x[:,0,0,8:10]
    v = np.tan(np.deg2rad(21.5))
    depth = (.45-.053)/(.573576436-(.5-uv[:,1])*2*v*.819152044)
    r = 1000*((uv[:,0]-.5)*2*v*320/192*depth-.18*slot)
    return a,x,slot,np.round(r,8)


def inputs(h, inverse):
    """Two aligned views: 15 absolute scores and features for pairwise decisions."""
    a,x,slot,r = geometry(h)
    n = len(a)
    i = np.arange(n)[:,None]
    col = lambda z:np.broadcast_to(z,(n,15))
    row = lambda z:col(z[:,None])
    err = row(r)-D
    pos = row(D[a[:,1]])
    ds = D[None,:,None]-D[a][:,None,:]
    dg = G[None,:,None]-G[a][:,None,:]
    # The three offset probes share position. Ties use the first canonical probe.
    nearest = (abs(ds)+abs(dg)).argmin(2)
    matched = (ds==0)&(dg==0)
    geom = [err, abs(err), abs(err+4), abs(err+8), col(G)]
    start = [row(slot),row(x[:,0,0,9]),row(x[:,0,0,10])]
    direct = np.stack(geom+[row(r),col(D)]+start+[
        col(D)==pos, pos, col(D)-pos, abs(col(D)-pos),
        row(r)-pos, (row(r)-pos)**2, ds[i,np.arange(15),nearest],
        dg[i,np.arange(15),nearest], matched.any(2)],-1)
    edge = geom+[col(D)]+start
    if not inverse:
        return direct,np.stack(edge,-1)
    f = x[:,:,:,4:6]
    c = f.min(3)
    gap = x[:,:,:,3]*1000
    hgt = 1000*(x[:,:,0:1,9]-x[:,:,:,9])
    u = 1000*(x[:,:,:,8]-x[:,:,0:1,8])
    support = ((c[:,:,9]>.2)&(hgt[:,:,9]>80.)).astype(float)
    observed = [c[:,:,9],gap[:,:,9],hgt[:,:,9],abs(hgt[:,:,8]-hgt[:,:,9]),abs(u[:,:,8]-u[:,:,9]),
         c.max(2),f.max((2,3)),u[:,:,9],c[:,:,4],hgt[:,:,4],u[:,:,4],gap[:,:,4],
         gap[:,:,3],c[:,:,3],f[:,:,3,1]-f[:,:,3,0],f[:,:,4,1]-f[:,:,4,0],
         hgt[:,:,5],hgt[:,:,8],gap[:,:,8]-gap[:,:,9],1000*(x[:,:,9,10]-x[:,:,0,10]),
         np.maximum(0,hgt[:,:,4:].max(2)-hgt[:,:,9])]
    v = np.stack(observed,-1)
    close = v[i,nearest]
    # Evidence at identical interventions and at matched positions. -10 means absent.
    match = lambda s:np.where(matched,s[:,None,:],-10.).max(2)
    same_pos = lambda s:np.where(ds==0,s[:,None,:],-10.).max(2)
    z=[]
    for val in [support,hgt[:,:,9],c[:,:,9],gap[:,:,9]]:
        z.extend([match(val),same_pos(val)])
    z.extend([same_pos(support)-support.max(1)[:,None],
              (support[:,None,:]*(abs(ds)+abs(dg))).sum(2),
              np.min(abs(ds)+(1-support[:,None])*80,axis=2)])
    direct = np.concatenate([direct,close,np.broadcast_to(v[:,0:1],close.shape),
                 np.broadcast_to(v[:,3:4],close.shape),np.stack(z,-1)],axis=2)
    near = (abs(ds)+3*abs(dg)).argmin(2)
    end = (c[:,:,9]>.2).astype(float)
    edge += [col(D)==pos,col(D)==0,matched.any(2),row(r),pos,ds[i,np.arange(15),near],
             dg[i,np.arange(15),near]]
    for val in [end,c[:,:,9],gap[:,:,9],hgt[:,:,9],abs(hgt[:,:,8]-hgt[:,:,9]),u[:,:,9],
                c.max(2),f.max((2,3)),gap[:,:,4],u[:,:,3],hgt[:,:,3],f[:,:,3,1]-f[:,:,3,0]]:
        edge.append(val[i,near])
    for val in [end,c[:,:,9],hgt[:,:,9],gap[:,:,9]]:
        edge.extend([np.where(matched,val[:,None,:],-1).max(2),
                     np.where(ds==0,val[:,None,:],-1).max(2)])
    return direct,np.stack(edge,-1)


def pairs(attr):
    a,b = np.where(~np.eye(15,dtype=bool))
    if attr:
        keep=(G[a]==G[b])|(D[a]==D[b])
        a,b=a[keep],b[keep]
    return a,b


def crossed(z,a,b):
    return np.concatenate([z[:,a],z[:,b],z[:,a,:6]-z[:,b,:6]],axis=-1)


def conflict_weights(y, r, a, b):
    """A witness needs opposite preferences and disjoint successful sets.

    With binary terminal utility, two solvable histories incur 1/2 mean
    regret if merged iff no successful action can be used for both.
    """
    y=np.asarray(y,float)
    conflict = (y@y.T==0)&y.any(1)[:,None]&y.any(1)[None,:]
    kernel = np.exp(-.5*((r[:,None]-r[None,:])/10.)**2)
    sign = y[:,a]-y[:,b]
    neg = (conflict*kernel)@(sign<0).astype(float)
    pos = (conflict*kernel)@(sign>0).astype(float)
    # Avoid cancellation, and give CART identical sample weights across BLAS builds.
    opposite = np.where(sign<0,pos,neg)
    return np.round(np.minimum(1.,opposite)*(sign!=0),6)


def credit(c):
    """Controlled changes in position and profile, averaged over both paths."""
    u,v=np.indices((15,15))
    x=u//5*5+v%5
    z=v//5*5+u%5
    position=(c[:,u,x]+c[:,z,v])*.5
    profile=(c[:,u,z]+c[:,x,v])*.5
    return position,profile


def aggregate(q,c,attr):
    # Bounded disagreement proxy from marginals, not an independence claim.
    c=c*(q[:,:,None]+q[:,None,:]-2*q[:,:,None]*q[:,None,:])
    if attr:
        pos,grip=credit(c)
        c=pos+grip
    else:pos=grip=None
    adj=(softmax(6*q,axis=1)[:,None,:]*c).sum(2)
    return np.round(q+.25*adj,12),pos,grip


def direct_model(X,y,nt=160,seed=SEED):
    return ExtraTreesRegressor(n_estimators=nt,min_samples_leaf=2,max_features=.55,
        random_state=seed,n_jobs=1).fit(X.reshape(-1,X.shape[-1]),y.astype(float).ravel())


def score_direct(model,X):
    return model.predict(X.reshape(-1,X.shape[-1])).reshape(len(X),15)


def contrast_model(z,r,y,witness,attr,seed=SEED+1):
    a,b=pairs(attr)
    design=crossed(z,a,b)
    label=y[:,a].astype(float)-y[:,b]
    weights=conflict_weights(y,r,a,b) if witness else np.ones_like(label)
    keep=weights>0
    model=ExtraTreesRegressor(n_estimators=40,min_samples_leaf=4,max_features=.4,
                              random_state=seed,n_jobs=1)
    return model.fit(design[keep],label[keep],sample_weight=weights[keep])


def score_edges(model,z,attr):
    a,b=pairs(attr)
    c=np.zeros((len(z),15,15))
    for i in range(0,len(z),64):
        x=crossed(z[i:i+64],a,b)
        c[i:i+64,a,b]=model.predict(x.reshape(-1,x.shape[-1])).reshape(len(x),-1)
    return .5*(c-c.transpose(0,2,1))


class Reader:
    """Fixed 160+40 tree reader, one terminal action per target."""
    def __init__(self,W=True,I=True,A=True):
        self.W,self.I,self.A=W,I,A
    def fit(self,h,y):
        X,z=inputs(h,self.I)
        self.main=direct_model(X,y)
        self.edge=contrast_model(z,geometry(h)[-1],y,self.W,self.A)
        return self
    def scores(self,h):
        X,z=inputs(h,self.I)
        q=score_direct(self.main,X)
        c=score_edges(self.edge,z,self.A)
        return q,aggregate(q,c,self.A)
    def choose(self,h):
        return self.scores(h)[1][0].argmax(1)
