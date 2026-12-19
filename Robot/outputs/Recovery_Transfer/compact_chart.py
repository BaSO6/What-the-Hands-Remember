"""Development on a local three-position chart. All fits use 60 scenes only."""
import numpy as np,csv,sys
from compact_dev import xyz,get,count
from sklearn.ensemble import ExtraTreesRegressor as ET
import action_model as M

def chart(h):
    a,x,k,r=M.geometry(h)
    pos=np.argsort(M.POS)
    return pos[np.argsort(np.abs(r[:,None]+4-M.POS[pos]),axis=1,kind='stable')[:,:3].mean(1).astype(int)[:,None]+np.array([-1,0,1])]

def window(h,y=None):
    w=chart(h)
    j=w[:,:,None]+np.array([0,5,10])[None,None,:]
    if y is None:return j
    return y[np.arange(len(y))[:,None,None],j]

def components(h,mode):
    a,x,k,r=M.geometry(h)
    i=np.arange(len(r))[:,None]
    pick=chart(h)
    y=xyz(h,True,'extra')[i,pick]
    d=M.POS[pick]
    e=(r[:,None]+4.-d)
    t=M.D[a[:,1]]
    rho=r[:,None]+4-M.D[a]
    dx=y[:,:,18]-2
    dist=d[:,:,None]-M.D[a][:,None,:]
    f=x[:,:,:,4:6];mn=f.min(3);mx=f.max(3)
    v=1000*(x[:,:,0:1,9]-x[:,:,:,9])
    u=1000*(x[:,:,:,8]-x[:,:,0:1,8])
    gap=x[:,:,:,3]*1000
    support=((mn[:,:,9]>.2)&(v[:,:,9]>80)).astype(float)
    # Six fixed breakpoints for sample-relative spatial features. No simulator state.
    base=[e,abs(e),abs(e+4),abs(e+8),abs(e-10),abs(e+14),dx,abs(dx),
         np.broadcast_to((r+4.)[:,None],e.shape),np.broadcast_to((r+4.-t)[:,None],e.shape),
         d,d-t[:,None],d==t[:,None],d==0]
    near=(abs(dist)).argmin(2);idx=np.arange(len(r))[:,None]
    if mode=='simple':return np.stack(base,-1)
    if mode=='extra':return y
    if mode=='orig':return M.inputs(h,True)[0][i,pick+10]
    if mode=='orig3':return M.inputs(h,True)[0].reshape(len(r),3,5,-1).transpose(0,2,1,3)[i,pick].reshape(len(r),3,-1)
    if mode=='tight':return y[:,:,np.r_[0:22,45:68,89:97]]
    def same(z):return np.where(dist==0,z[:,None,:],-10.).max(2)
    base+=[same(z) for z in [support,mn[:,:,9],v[:,:,9],gap[:,:,9],abs(v[:,:,8]-v[:,:,9])]]
    base+=[np.min(abs(dist)+(1-support[:,None,:])*80,axis=2),same(support)-support.max(1)[:,None]]
    fin=[support,v[:,:,9],gap[:,:,9],mn[:,:,9],abs(v[:,:,8]-v[:,:,9]),v[:,:,9]-v[:,:,5],abs(u[:,:,8]-u[:,:,9])]
    early=[mn.max(2),mx.max(2),gap[:,:,3],gap[:,:,4],mn[:,:,3],mn[:,:,4],mx[:,:,4],f[:,:,3,1]-f[:,:,3,0],
             u[:,:,3],v[:,:,3],v[:,:,4],u[:,:,4],gap[:,:,3]-gap[:,:,4],mn[:,:,4]-mn[:,:,3],gap[:,:,4]-gap[:,:,9]]
    if mode in ('sense','dynamics','touch','focused','geom_touch'):
        for m in (fin if mode=='focused' else fin+early):
            base.extend([m[idx,near],np.broadcast_to(m[:,0:1],e.shape),np.broadcast_to(m[:,3:4],e.shape)])
    if mode in ('dynamics','touch','geom_touch'):
        # Is the response from the same side or the opposite side of the object's reference?
        probes=rho[:,[0,3]]
        for j,l in enumerate((0,3)):
            delta=dist[:,:,l]
            b=probes[:,j:j+1]
            base.extend([b*e,b*e>0,abs(b)*abs(e),delta,abs(delta),
                np.minimum(abs(b),abs(e)),np.maximum(abs(b),abs(e))])
            for g in [support, mn[:,:,9],gap[:,:,3]-gap[:,:,4],v[:,:,9],mn[:,:,4]]:
                base.extend([g[:,l:l+1]*(e*b>0),g[:,l:l+1]*(delta==0)])
    if mode=='geom_touch':
        base.extend([abs(dx)+abs(e)*v for v in [.1,.3,1.]])
        base.extend([dx*e,dx+e,dx-e,abs(dx+e),abs(dx-e)])
    if mode in ('dynamics','touch'):
        for m in fin+early:
            base.extend([np.broadcast_to((m[:,3:4]-m[:,1:2]),e.shape),
                         np.broadcast_to((m[:,2:3]-m[:,1:2]),e.shape)])
    return np.stack(base,-1)

def train(h,y,feat,code,leaf=3,seed=M.SEED):
    X=components(h,feat)
    z=window(h,y)
    n=len(y)
    flat=code in ['one','onecenter']
    w=None;A=z
    if code in ('center','onecenter'):A=z-z.mean((1,2))[:,None,None]
    elif code=='cap':A=np.concatenate([z,z.max(2,keepdims=True)],2)
    elif code=='echo':
        # Predict regret against success of a repeatable probe as well as absolute value.
        Q=np.take_along_axis(y,h[0],axis=1).max(1)
        A=z-Q[:,None,None]
    elif code=='flip':
        dif=z-(z.max(2)[:,:,None]+z.mean(1)[:,None,:])/2
        A=np.concatenate([z,dif],2)
    elif code=='can':w=np.repeat(y.any(1),3)
    elif code=='structure':
        v=z.max(2)
        dif=v[:,:,None]-v[:,None,:]
        A=np.concatenate([z,v[:,:,None],dif],axis=2)
    elif code=='reference':
        v=z.max(2);A=np.concatenate([z,(v-v.mean(1)[:,None])[:,:,None]],axis=2)
    elif code=='relative':
        v=z.max(2);A=z-v.mean(1)[:,None,None]
    inp=X.reshape(n,-1) if flat else X.reshape(3*n,-1)
    nt=200 if flat else 66
    m=ET(n_estimators=nt,min_samples_leaf=leaf,max_features=.55,random_state=seed,n_jobs=1)
    m.fit(inp,A.reshape(len(inp),-1),sample_weight=w)
    return m

def predict(model,h,feat):
    n=len(h[0])
    X=components(h,feat)
    z=model.predict(X.reshape(-1,model.n_features_in_))
    scores=z.reshape(n,3,-1)[:,:,:3]
    labels=window(h)
    Q=np.full((n,15),-np.inf)
    Q[np.arange(n)[:,None,None],labels]=scores
    return Q.argmax(1)

def run():
    t,y,_=get('dev')
    tags=['legacy','design','tuning'];tests=[get(name) for name in tags]
    one=tuple(np.concatenate([h[j] for h,_,_ in tests]) for j in (0,1))
    a=[]
    for feat in ('simple','orig','orig3','extra','tight','focused','sense','dynamics','geom_touch'):
        for code in ('plain','one','onecenter','cap','center','can','echo','flip','structure','reference','relative'):
            for leaf in [3]:
                model=train(t,y,feat,code,leaf)
                u=predict(model,one,feat)
                s=count(tags,tests,u)
                a.append(dict(feat=feat,code=code,leaf=leaf,trees=model.n_estimators,
                     dims=model.n_features_in_,nodes=sum(i.tree_.node_count for i in model.estimators_),**s))
        print(feat,'complete',flush=True)
    with open('compact/chart.csv','w',newline='') as f:
        writer=csv.DictWriter(f,list(a[0]),lineterminator='\n');writer.writeheader();writer.writerows(a)
if __name__=='__main__':run()
