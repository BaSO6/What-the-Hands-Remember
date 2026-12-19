"""Early development experiments, not used for new test model selection after freezing."""
import numpy as np
from memory import read
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
import methods as m
from pathlib import Path

S=np.array([0,-40,-20,20,40])
D=S[np.arange(15)%5]
G=np.arange(15)//5
def raw(split):
    return read('data/'+split+'.npz'),np.load('data/'+split+'_y.npz')['y'].astype(float)
def canon(history):
    a,x=history
    idx=np.argsort(a,axis=1)
    return np.take_along_axis(a,idx,1),x[np.arange(len(x))[:,None],idx]
def simple(history):
    a,x=canon(history)
    sl=np.arange(len(x))%3-1
    v=x[:,0,0,8:10]
    depth=(.45-.053)/(.573576436-(.5-v[:,1])*2*np.tan(np.deg2rad(21.5))*.819152044)
    ray=1000*((v[:,0]-.5)*2*np.tan(np.deg2rad(21.5))*320/192*depth-.18*sl)
    return a,x,sl,ray
def feats(history,form,geom=0):
    a,x,sl,ray=simple(history)
    n=len(a)
    col=lambda v:np.broadcast_to(v,(n,15))
    def row(v):return col(v[:,None])
    if geom==1:ray=1000*((x[:,0,0,8]-.5)*2*np.tan(np.deg2rad(21.5))*320/192*.657-.18*sl)
    dr=row(ray)-D
    T=[dr,abs(dr),abs(dr+4),abs(dr+8),col(G)]
    if form=='geom':return np.stack(T,axis=-1)
    T+= [row(ray),col(D),row(sl),row(x[:,0,0,9]),row(x[:,0,0,10])]
    if form=='pose':return np.stack(T,axis=-1)
    f=x[:,:,:,4:6]
    gap=1000*x[:,:,:,3]
    h=x[:,:,0:1,9]-x[:,:,:,9]
    cert=f.min(3)
    u=x[:,:,:,8]-x[:,:,0:1,8]
    lift=h[:,:,9]
    O=[cert[:,:,9],gap[:,:,9],lift,h[:,:,8]-lift,abs(h[:,:,8]-lift),cert.max(2),f.max((2,3)),u[:,:,9]]
    L=O+[gap[:,:,3],gap[:,:,4],gap[:,:,5],cert[:,:,3],cert[:,:,4],cert[:,:,5],h[:,:,3],h[:,:,4],
         h[:,:,5],u[:,:,3],u[:,:,4],u[:,:,5],u[:,:,8],x[:,:,9,10],f[:,:,3,0]-f[:,:,3,1],f[:,:,4,0]-f[:,:,4,1]]
    rad=D[a]
    delta=col(D)[:,:,None]-rad[:,None,:]
    levels=col(G)[:,:,None]-G[a][:,None,:]
    idd=(abs(delta)+abs(levels)).argmin(2)
    idx=np.arange(n)[:,None]
    T+= [col(D)==row(rad[:,1]),row(rad[:,1]),col(D)-row(rad[:,1]),abs(col(D)-row(rad[:,1])),
         (row(ray)-row(rad[:,1])),(row(ray)-row(rad[:,1]))**2,delta[idx,np.arange(15),idd],
         levels[idx,np.arange(15),idd],(a[:,None,:]==np.arange(15)[None,:,None]).any(2)]
    if form=='id':return np.stack(T,axis=-1)
    if form in ('min','full','near','exact','contact','long'):
        for r in (L if form in ('full','long') else O):
            T+=[r[idx,idd]]
            if form in ('min','full','long','contact'):
                T+=[row(r[:,k]) for k in range(4)]
            if form=='contact':T+=[row(r[:,0]-r[:,1]),row(r[:,1]-r[:,2]),row(r[:,2]-r[:,3])]
        if form=='long':
            for r in x.reshape(n,-1).T:T+=[row(r)]
    return np.stack(T,axis=-1)
def fit(train,y,test,mode='et',nt=100,leaf=4,mf=.55,weight='none',seed=391,nj=2):
    w=None
    if weight=='can':w=np.repeat(y.any(1),15)
    if weight=='equal':w=np.repeat(1/np.maximum(1,y.sum(1))*y.any(1),15)
    model=(ExtraTreesRegressor if mode=='et' else RandomForestRegressor)(n_estimators=nt,max_features=mf,min_samples_leaf=leaf,n_jobs=nj,random_state=seed)
    return model.fit(train.reshape(len(y)*15,-1),y.ravel(),sample_weight=w).predict(test.reshape(len(test)*15,-1)).reshape(len(test),15)
def result(history,y,p):
    a,x=history
    idx=np.arange(len(y))
    failed=~np.take_along_axis(y,a,1).any(1)
    val=y[idx,p].astype(bool)
    return np.array([val.sum(),(val&failed).sum(),(val&~failed).sum()])
if __name__=='__main__':
    h,y=raw('dev')
    t,z=raw('design')
    for form in ('geom','pose','id','near','min','full','contact','long'):
        train,test=feats(h,form),feats(t,form)
        print(form,train.shape,flush=True)
        for weight in ['none','can','equal']:
            q=fit(train,y,test,nt=100,weight=weight)
            print(weight,'all',result(t,z,q.argmax(1)),'slow',result(t,z,q[:,10:].argmax(1)+10),flush=True)
