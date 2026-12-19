"""Exploration only. Read only dev/legacy/design/tuning. Never release as confirmation."""
import csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor as ET
from memory import read
import action_model as M

def get(tag):
    assert tag in ('dev','legacy','design','tuning')
    h=read(f'data/{tag}.npz')
    y=np.load(f'data/{tag}_y.npz')['y'].astype(float)
    test=~np.take_along_axis(y,h[0],axis=1).any(1)
    return h,y,test

def xyz(h,inverse=True,geometry='r4'):
    a,x,sl,r=M.geometry(h)
    v=np.tan(np.deg2rad(21.5))
    uv=x[:,0,0,8:10]
    dep=.397/(.573576436-(.5-uv[:,1])*2*v*.819152044)
    depx=np.round(1000*(.98-dep*(.819152044+(.5-uv[:,1])*2*v*.573576436)-.46),7)
    ar=np.round(x[:,0,0,10]*dep*dep*1e4,7)
    e=(r[:,None]-M.POS)+4.
    t=M.D[a[:,1]]
    dp=M.POS[None,:]-t[:,None]
    n=len(a)
    B=[e,abs(e),abs(e+4),abs(e+8),np.broadcast_to(M.POS,(n,5)),dp,abs(dp),dp==0]
    R=[r,sl,t,r-t,x[:,0,0,9],x[:,0,0,10],depx,ar]
    if geometry=='extra':
        R+=[np.abs(depx),np.abs(depx-2),np.abs(depx+2)]
        B+=[abs(e+12),abs(e-4),abs(e-8),np.minimum(np.abs(e),np.abs(e+20))]
    G=[np.stack(B,-1),np.broadcast_to(np.stack(R,-1)[:,None,:],(n,5,len(R)))]
    if inverse:
        f=x[:,:,:,4:6]
        c=f.min(3)
        gap=x[:,:,:,3]*1000
        hgt=1000*(x[:,:,0:1,9]-x[:,:,:,9])
        u=1000*(x[:,:,:,8]-x[:,:,0:1,8])
        good=((c[:,:,9]>.2)&(hgt[:,:,9]>80.)).astype(float)
        V=[good,hgt[:,:,9],c[:,:,9],gap[:,:,9],abs(hgt[:,:,8]-hgt[:,:,9]),abs(u[:,:,8]-u[:,:,9]),
          c.max(2),f.max((2,3)),u[:,:,9],c[:,:,4],hgt[:,:,4],u[:,:,4],gap[:,:,4],
          gap[:,:,3],c[:,:,3],f[:,:,3,1]-f[:,:,3,0],f[:,:,4,1]-f[:,:,4,0],
          hgt[:,:,5],hgt[:,:,8],gap[:,:,8]-gap[:,:,9],1000*(x[:,:,9,10]-x[:,:,0,10]),
          np.maximum(0,hgt[:,:,4:].max(2)-hgt[:,:,9])]
        s=np.stack(V,-1)
        dist=(M.POS[None,:,None]-M.D[a][:,None,:])
        nearest=(abs(dist)).argmin(2)
        near=s[np.arange(n)[:,None],nearest]
        for w in (s[:,0:1],s[:,3:4],near):
            G.append(np.broadcast_to(w,near.shape))
        pos=lambda z:np.where(dist==0,z[:,None,:],-10).max(2)
        G.append(np.stack([pos(z) for z in V[:5]]+[pos(good)-good.max(1)[:,None],
           np.min(abs(dist)+(1-good[:,None,:])*80,axis=2),
           np.sum(abs(dist)*good[:,None,:],axis=2)],-1))
    return np.concatenate(G,axis=2)

def array(h,form):
    if form in ('r4','extra','r4_nodyn'):
        return xyz(h,form!='r4_nodyn',form)
    x,z=M.inputs(h,True)
    if form=='raw':return x
    if form=='slow':return x[:,10:]
    if form=='common':return x.reshape(len(x),3,5,-1).transpose(0,2,1,3).reshape(len(x),5,-1)
    if form=='view':return z.reshape(len(z),3,5,-1).transpose(0,2,1,3).reshape(len(z),5,-1)
    if form=='zslow':return z[:,10:]
    if form=='r4old':return x[:,10:]
    raise KeyError(form)

def fit(X,y,form,leaf=2,mf=.55,seed=M.SEED,transform='plain'):
    n,j,d=X.shape
    nt=200//j
    w=None
    if transform=='mean':
        y=y-y.mean(1)[:,None]
    if transform=='can':w=np.repeat(y.any(1),j)
    if transform=='balanced':w=np.repeat(1/np.maximum(y.sum(1),1),j)
    if j==15:t=y.reshape(-1)
    elif form in ('slow','zslow'):t=y[:,10:].ravel()
    else:t=y.reshape(n,3,5).transpose(0,2,1).reshape(-1,3)
    model=ET(n_estimators=nt,min_samples_leaf=leaf,max_features=mf,random_state=seed,n_jobs=1)
    return model.fit(X.reshape(-1,d),t,sample_weight=w)

def evaluate(model,X):
    n,j,d=X.shape
    q=model.predict(X.reshape(-1,d))
    if q.ndim==1:
        q=q.reshape(n,j)
        return q.argmax(1)+(10 if j==5 else 0)
    return q.reshape(n,5,3).transpose(0,2,1).reshape(n,15).argmax(1)

def count(tags,sets,z):
    res={};s=0
    for tag,(h,y,m) in zip(tags,sets):
        hits=y[np.arange(len(y)),z[s:s+len(y)]]
        res[tag]=int(hits.sum());res[tag+'_fail']=int(hits[m].sum())
        s+=len(y)
    return res

def run():
    t,y,_=get('dev')
    tags=['legacy','design','tuning']
    tests=[get(name) for name in tags]
    one=tuple(np.concatenate([h[j] for h,_,_ in tests]) for j in (0,1))
    results=[]
    for form in ('raw','slow','zslow','r4old','common','view','r4','extra','r4_nodyn'):
        X=array(t,form);T=array(one,form)
        for method in ('plain','mean','can','balanced'):
            for leaf in (2,4):
                model=fit(X,y,form,leaf=leaf,transform=method)
                z=evaluate(model,T)
                stats=count(tags,tests,z)
                results.append(dict(design_id=form,transform=method,leaf=leaf,trees=model.n_estimators,
                    features=X.shape[-1],nodes=sum(i.tree_.node_count for i in model.estimators_),**stats))
    with open('compact/multioutput.csv','w',newline='') as f:
        writer=csv.DictWriter(f,list(results[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(results)
    for r in results[::8]:print(r)
if __name__=='__main__':run()
