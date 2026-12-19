"""Development: transport measured within-fixture command contrasts to untried commands."""
import numpy as np
from probe_dev import *
from field_dev import input_arrays, reg
from itertools import product
def response_features(h):
    a,x,s,r=simple(h)
    n=len(a)
    focal=2*np.tan(np.deg2rad(43/2))
    u,v,area=np.moveaxis(x[:,:,:,8:],-1,0)
    depth=.397/(.573576436-(.5-v)*focal*.819152044)
    Y=1000*(depth*focal*320/192*(u-.5)-.18*s[:,None,None])
    X=1000*(.98-depth*(.819152044+(.5-v)*focal*.573576436)-.46)
    du=Y-Y[:,:,:1]
    dx=X-X[:,:,:1]
    ratio=area/np.maximum(area[:,:,:1],1.e-5)
    f=x[:,:,:,4:6]
    mx=f.max(-1)
    mn=f.min(-1)
    gap=x[:,:,:,3]*1000
    lift=1000*(v[:,:,:1]-v)
    motor=abs(x[:,:,:,6:8]).mean(-1)
    support=(mn[:,:,9]>.2)&(lift[:,:,9]>100)
    # differences from a given trial, in action coordinates
    extended=[du[:,:,2],du[:,:,3],du[:,:,4],dx[:,:,2],dx[:,:,3],dx[:,:,4],ratio[:,:,2],ratio[:,:,3],
              gap[:,:,2],gap[:,:,3],gap[:,:,4],mn[:,:,3],mn[:,:,4],mx[:,:,3],mx[:,:,4],
              f[:,:,3,1]-f[:,:,3,0],f[:,:,4,1]-f[:,:,4,0],np.min(gap[:,:,4:],axis=2),
              abs(du[:,:,9]-du[:,:,8]),ratio[:,:,9],(mx>0.2).mean(-1),abs(f[:,:,3,1]-f[:,:,3,0]),
              gap[:,:,8]-gap[:,:,9],mn[:,:,8]-mn[:,:,9],mn[:,:,5],motor[:,:,3],motor[:,:,4]]
    compact=[support.astype(float),lift[:,:,9],gap[:,:,9],mn[:,:,9],mn.max(-1),mx.max(-1),
             gap[:,:,4],du[:,:,3],du[:,:,4],lift[:,:,4],lift[:,:,4:].max(2)-lift[:,:,9],
             f[:,:,3,1]-f[:,:,3,0],f[:,:,4,1]-f[:,:,4,0]]
    return a,x,s,r, X[:,0,0], area[:,0,0]*depth[:,0,0]**2, np.stack(compact,-1),np.stack(extended,-1)
def action_view(h,kind):
    a,x,s,r,r_x,area,v,w=response_features(h)
    n=len(a);i=np.arange(n)[:,None]
    col=lambda z:np.broadcast_to(z,(n,15))
    row=lambda z:col(z[:,None])
    sl=row(s)
    ds=D[None,:,None]-D[a][:,None,:]
    dg=G[None,:,None]-G[a][:,None,:]
    exact=(ds==0)&(dg==0)
    near=(abs(ds)+3*abs(dg)).argmin(-1)
    dv=row(r)-D
    probe=row(D[a[:,1]])
    off=col(D)
    level=col(G)
    direction=off/probe
    near_d=ds[i,np.arange(15),near]
    near_g=dg[i,np.arange(15),near]
    center=[dv,abs(dv),abs(dv+4),abs(dv+8),level,near_d,abs(near_d),near_g,exact.any(-1),row(r_x),row(area),sl]
    obj=[row(r),probe,off,direction,(row(r)-probe),np.abs(row(r)-probe),abs(off-probe),abs(off)]
    raw=v[i,near]
    tr=np.concatenate([v,w],-1)
    orient=np.where(ds>=0,1.,-1.)
    dist=np.exp(-abs(ds)/12-abs(dg)*.6); dist/=dist.sum(2,keepdims=True)
    weighted=(v[:,None,:,:]*dist[:,:,:,None]).sum(2)
    slope=(v[:,1]-v[:,0])/D[a[:,1],None]
    predicted=v[:,0:1]+np.clip(direction,-1,2)[:,:,None]*(v[:,1:2]-v[:,0:1])+v[:,G+1]-v[:,1:2]
    step=(v[:,G+1]-v[:,1:2])
    shocks=np.concatenate([slope*20,v[:,2]-v[:,1],v[:,3]-v[:,2]],-1)
    stamps=np.broadcast_to(shocks[:,None],(n,15,shocks.shape[-1]))
    post=(row(r)-off)[:,:,None]+tr[i,near,7:9]
    # End condition and candidate-specific support.
    held=v[:,:,0]>0
    cert=[(held[:,None]&exact).any(2),(held[:,None]&(ds==0)).any(2),
          ((~held[:,None])&exact).any(2),np.min(abs(ds)+80*(~held[:,None]),2),
          np.min(abs(ds)+abs(dg)*6+80*(~held[:,None]),2),
          row(held.sum(1)),(np.abs(ds)*held[:,None]).sum(2)]
    ref=np.stack(center+cert,-1)
    meta=np.stack(obj,-1)
    base=input_arrays(h)
    if kind=='physical':parts=[ref,raw]
    elif kind=='kernel':parts=[ref,weighted,raw]
    elif kind=='minimal':parts=[ref,meta,raw]
    elif kind=='pose':parts=[ref,meta,raw,w[i,near],post]
    elif kind=='slopes':parts=[ref,meta,raw,stamps]
    elif kind=='delta':parts=[ref,meta,raw,step,predicted,post]
    elif kind=='both':parts=[ref,meta,raw,step,predicted,post,stamps,w[i,near]]
    elif kind=='basis':parts=[base]
    elif kind=='augment':parts=[base,predicted,step,weighted,post,ref]
    elif kind=='shift':parts=[base,predicted,step,stamps]
    elif kind=='geometry':parts=[ref,meta,raw,weighted,post,w[i,near],stamps]
    else:raise KeyError(kind)
    return np.concatenate(parts,axis=2)
def sweep(setting):
    kind,leaf=setting
    h,y=raw('dev')
    t0,z0=raw('design');t1,z1=raw('tuning');t=tuple(np.concatenate((r,s),0) for r,s in zip(t0,t1))
    x=action_view(h,kind);T=action_view(t,kind)
    q=reg(x,y,T,np.ones(len(y)),leaf=leaf,nt=200,seed=62190823)
    def summarize(p):
        return [*result(t0,z0,p[:len(z0)])[:2],*result(t1,z1,p[len(z0):])[:2]]
    return [kind,leaf,x.shape[-1],*summarize(q.argmax(1)),*summarize(10+q[:,10:].argmax(1))]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(12) as p:
        for row in p.imap(sweep,product(['physical','kernel','minimal','pose','slopes','delta','both','basis','augment','shift','geometry'],[2,5])):
            print(*row,flush=True)
