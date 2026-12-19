"""Development: estimated preferences under controlled action exchanges."""
import numpy as np
from field_dev import input_arrays,reg
from probe_dev import raw,result,simple,S,D,G
from sklearn.ensemble import ExtraTreesRegressor
from itertools import product

def transform(h,feature):
    a,x,s,r=simple(h)
    n=len(a)
    i=np.arange(n)[:,None]
    col=lambda v:np.broadcast_to(v,(n,15))
    row=lambda v:col(v[:,None])
    e=row(r)-D
    dat=[e,abs(e),abs(e+4),abs(e+8),col(G),col(D),row(s),row(x[:,0,0,9]),row(x[:,0,0,10])]
    if feature=='basic':return np.stack(dat,-1)
    f=x[:,:,:,4:6];g=x[:,:,:,3]*1000
    height=1000*(x[:,:,0:1,9]-x[:,:,:,9])
    ux=1000*(x[:,:,:,8]-x[:,:,0:1,8])
    c=f.min(-1);m=f.max(-1)
    ds=D[None,:,None]-D[a][:,None,:]
    dg=G[None,:,None]-G[a][:,None,:]
    near=(np.abs(ds)+np.abs(dg)*3).argmin(2)
    ideal=(ds==0)&(dg==0)
    support=(c[:,:,9]>.2).astype(float)
    vals=[support,c[:,:,9],g[:,:,9],height[:,:,9],abs(height[:,:,8]-height[:,:,9]),ux[:,:,9],
          c.max(-1),m.max(-1),g[:,:,4],ux[:,:,3],height[:,:,3],f[:,:,3,1]-f[:,:,3,0]]
    reps=[col(D)==row(D[a[:,1]]),col(D)==0,ideal.any(2),row(r),row(D[a[:,1]]),
          ds[i,np.arange(15),near],dg[i,np.arange(15),near]]
    for v in vals:
        reps.append(v[i,near])
    for v in [support,c[:,:,9],height[:,:,9],g[:,:,9]]:
        reps+=[np.where(ideal,v[:,None,:],-1).max(2),np.where(ds==0,v[:,None,:],-1).max(2)]
    if feature in ('global','full'):
        for v in vals:
            reps.extend([row(v[:,0]),row(v[:,3])])
    if feature=='full':return input_arrays(h)
    return np.stack(dat+reps,-1)

def choose(y,h,kind):
    aa,bb=np.where(~np.eye(15,dtype=bool))
    if kind=='slow':mask=(aa>=10)&(bb>=10)
    if kind=='fast':mask=(aa<5)&(bb<5)
    if kind=='lateral':mask=(G[aa]==G[bb])
    if kind=='axis':mask=(G[aa]==G[bb])|(D[aa]==D[bb])
    if kind=='all':mask=np.ones(len(aa),bool)
    if kind=='neighbors':mask=((abs(D[aa]-D[bb])<=40)&(G[aa]==G[bb]))|(D[aa]==D[bb])
    if kind=='slowadj':mask=(aa>=10)&(bb>=10)&(abs(D[aa]-D[bb])<=40)
    return aa[mask],bb[mask]

def pair(X,aa,bb):
    z=X[:,aa,:]
    t=X[:,bb,:]
    return np.concatenate((z,t,z[:,:,:6]-t[:,:,:6]),axis=-1)

def pair_scores(h,y,t,feat,kind='axis',training='discord',seed=983,n_estimators=110,leaf=4,nj=1):
    x=transform(h,feat);T=transform(t,feat)
    aa,bb=choose(y,h,kind)
    Z=pair(x,aa,bb)
    R=y[:,aa]-y[:,bb]
    if training=='discord':
        mask=R!=0
    elif training=='all':
        mask=np.ones(R.shape,bool)
    elif training=='feasible':
        mask=np.broadcast_to(y.any(1)[:,None],R.shape)
    elif training=='union':
        mask=(y[:,aa]+y[:,bb])>0
    else:raise KeyError(training)
    fit=ExtraTreesRegressor(n_estimators=n_estimators,min_samples_leaf=leaf,max_features=.40,
                            n_jobs=nj,random_state=seed).fit(Z[mask],R[mask])
    val=np.zeros((len(T),15,15))
    for i in range(0,len(T),100):
        F=pair(T[i:i+100],aa,bb)
        val[i:i+100,aa,bb]=fit.predict(F.reshape(-1,F.shape[-1])).reshape(len(F),-1)
    return (val-val.transpose(0,2,1))*.5

def pool(q,C,kind,variant):
    if variant==0:return q.argmax(1)
    mask='slow' in kind or kind=='lateral'
    c=C[:,10:,10:] if mask else C
    r=q[:,10:] if mask else q
    p=np.arange(len(c))
    if variant==1:a=c.mean(2)
    if variant==2:a=c.min(2)
    if variant==3:a=r+.3*c.min(2)
    if variant==4:
        b=r.argsort(1)[:,-1]
        a=r+.3*c[p,:,b]
    if variant==5:a=r+.5*c.mean(2)
    if variant==6:
        prior=np.exp((r-r.max(1,keepdims=True))*6)
        prior/=prior.sum(1,keepdims=True)
        a=r+.4*(c*prior[:,None,:]).sum(2)
    return a.argmax(1)+(10 if mask else 0)
def run(args):
    h,y=raw('dev');t,z=raw('design')
    feat,kind,training=args
    q=reg(input_arrays(h),y,input_arrays(t),np.ones(len(y)),nt=120)
    c=pair_scores(h,y,t,feat,kind,training)
    rr=[result(t,z,pool(q,c,kind,j)) for j in range(7)]
    return [*args,*['/'.join(map(str,v[:2])) for v in rr]]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as p:
        for row in p.imap(run,product(['local','global'],['slow','lateral','axis','all'],['discord','feasible'])):
            print(*row,flush=True)
