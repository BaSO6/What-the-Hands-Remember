"""Development study: regress intervention effects instead of 15 unrelated outputs."""
from probe_dev import *
from itertools import product
from sklearn.ensemble import ExtraTreesRegressor
import sys

def input_arrays(h,inv=True):
    a,x,sl,ray=simple(h)
    n=len(x)
    base=feats(h,'id')
    f=x[:,:,:,4:6]
    gap=1000*x[:,:,:,3]
    hgt=1000*(x[:,:,0:1,9]-x[:,:,:,9])
    u=1000*(x[:,:,:,8]-x[:,:,0:1,8])
    cert=f.min(3)
    v=f.max(3)
    obs=[cert[:,:,9],gap[:,:,9],hgt[:,:,9],abs(hgt[:,:,8]-hgt[:,:,9]),abs(u[:,:,8]-u[:,:,9]),
         cert.max(2),v.max(2),u[:,:,9],cert[:,:,4],hgt[:,:,4],u[:,:,4],gap[:,:,4],
         gap[:,:,3],cert[:,:,3],f[:,:,3,1]-f[:,:,3,0],f[:,:,4,1]-f[:,:,4,0],
         hgt[:,:,5],hgt[:,:,8],gap[:,:,8]-gap[:,:,9],1000*(x[:,:,9,10]-x[:,:,0,10]),
         np.maximum(0,hgt[:,:,4:].max(2)-hgt[:,:,9])]
    # Match each candidate to observed attempts by actual physical control, never write order.
    d=D[None,:,None]-D[a][:,None,:]
    g=G[None,:,None]-G[a][:,None,:]
    idx=np.arange(n)[:,None]
    near=(abs(d)+abs(g)*3).argmin(2)
    O=np.stack(obs,-1)
    nom=O[:,0]
    slow=O[:,3]
    closest=O[idx,near]
    qs=np.broadcast_to(np.arange(15),(n,15))
    L=[base]
    if inv:
        # Estimate each past skill's terminal response and extrapolate only when required.
        L.extend([closest,np.broadcast_to(nom[:,None],closest.shape),np.broadcast_to(slow[:,None],closest.shape)])
        q=((cert[:,:,9]>.2)&(hgt[:,:,9]>80.)).astype(float)
        matched=(d==0)&(g==0)
        z=[]
        def match(q):return np.where(matched,q[:,None,:],-10.).max(2)
        def pos(q):return np.where(d==0,q[:,None,:],-10.).max(2)
        for r in [q,hgt[:,:,9],cert[:,:,9],gap[:,:,9]]:
            z.extend([match(r),pos(r)])
        z.extend([pos(q)-q.max(1)[:,None], (q[:,None,:]*(abs(d)+abs(g))).sum(2),np.min(abs(d)+(1-q[:,None])*80,axis=2)])
        L.append(np.stack(z,-1))
    return np.concatenate(L,axis=2)
def weights(y,h,typ):
    if typ=='none':return np.ones(len(y))
    if typ=='can':return y.any(1)+.0
    if typ=='eq':return y.any(1)/np.maximum(y.sum(1),1)
    # A common action exists iff two solvable binary outcome sets overlap.
    a,x,sl,r=simple(h)
    d=np.abs(r[:,None]-r[None,:])
    sol=y.any(1)
    incompatible=(y@y.T==0)&sol[:,None]&sol[None,:]
    D0=np.exp(-.5*(d/7)**2)
    frac=(D0*incompatible).sum(1)/np.maximum(1,(D0*sol).sum(1))
    if typ=='conf':return sol*(.1+frac)
    if typ=='hard':return .01+frac
    if typ=='margin':return sol*(.1+frac)/np.maximum(y.sum(1),1)
    raise KeyError(typ)

def reg(x,y,t,weight,leaf=3,mf=.55,nt=100,seed=523,nj=1):
    XX=x.reshape(-1,x.shape[-1])
    w=np.repeat(weight,x.shape[1])
    TT=t.reshape(-1,t.shape[-1])
    model=ExtraTreesRegressor(n_estimators=nt,min_samples_leaf=leaf,max_features=mf,n_jobs=nj,random_state=seed)
    q=model.fit(XX,y.reshape(len(XX),-1) if y.ndim==3 else y.reshape(-1),sample_weight=w).predict(TT)
    return q.reshape(len(t),t.shape[1],*q.shape[1:])
def field(h,y,t,inv,typ,mode,**k):
    x=input_arrays(h,inv)
    X=input_arrays(t,inv)
    wt=weights(y,h,typ)
    if mode=='flat':return reg(x,y,X,wt,**k)
    if mode=='center':return reg(x,y-y.mean(1,keepdims=True),X,wt,**k)
    Y=y.reshape(-1,3,5)
    # Exact conditional effect of changing position or grip at a shared checkpoint.
    fp=Y-Y.mean(2,keepdims=True)
    fg=Y-Y.mean(1,keepdims=True)
    interaction=fp-fp.mean(1,keepdims=True)
    terms=np.stack([fp,fg,interaction],-1).reshape(len(Y),15,3)
    if mode=='separate':
        return reg(x,terms[:,:,0],X,wt,**k)+reg(x,terms[:,:,1],X,wt,**k)-reg(x,terms[:,:,2],X,wt,**k)
    if mode=='multitask':
        q=reg(x,terms,X,wt,**k)
        return q[:,:,0]+q[:,:,1]-q[:,:,2]
    if mode=='two':
        return reg(x,terms[:,:,0],X,wt,**k)+reg(x,terms[:,:,1],X,wt,**k)
    if mode=='anchor':
        # Average effect of a position change relative to the four actual trials.
        act=canon(h)[0]
        yp=Y[np.arange(len(y))[:,None,None],G[None,:,None],act[:,None,:]%5].mean(2)
        yg=Y[np.arange(len(y))[:,None,None],act[:,None,:]//5,np.arange(15)[None,:,None]%5].mean(2)
        base=np.take_along_axis(y,act,1).mean(1,keepdims=True)
        dv=np.stack([.5*(y-yp+yg-base),.5*(y-yg+yp-base)],-1)
        return reg(x,dv,X,wt,**k).sum(2)
    raise KeyError(mode)

def override(h,q,kind):
    a,x,sl,ray=simple(h)
    if kind==0:return q.argmax(1)
    if kind==1:return q[:,10:].argmax(1)+10
    i=np.arange(len(x))
    support=(x[:,:,-1,4:6].min(2)>.2)&(x[:,:,0,9]-x[:,:,-1,9]>.1)
    best=(support*(1+a//5)).argmax(1)
    p=a[i,best]
    if kind==2:return np.where(support[:,3],a[:,3],q.argmax(1))
    if kind==3:return np.where(support[:,3],a[:,3],q[:,10:].argmax(1)+10)
    if kind==4:return np.where(support.any(1),p%5+10,q[:,10:].argmax(1)+10)
    if kind==5:return np.where(support[:,3],a[:,3],np.where(support[:,0]&(abs(ray+4)<17),10,q[:,10:].argmax(1)+10))
    if kind==6:return np.where(support.any(1),p,q.argmax(1))
    raise ValueError
def run(pair):
    h,y=raw('dev');t,z=raw('design')
    typ,mode=pair
    q=field(h,y,t,True,typ,mode)
    r=[result(t,z,override(t,q,j)) for j in range(7)]
    return [typ,mode,*['/'.join(map(str,rr[:2])) for rr in r]]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(10) as p:
        for row in p.imap(run,product(['none','can','eq','conf','hard','margin'],['flat','center','multitask','separate','anchor','two'])):
            print(*row,flush=True)
