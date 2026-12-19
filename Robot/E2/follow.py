from core import *
def proposal(y,t):
    w=weights(t)[:,None]
    R=np.sum(w*(1-y[:,[0]])*y[:,1:],axis=0)
    H=np.sum(w*y[:,[0]]*(1-y[:,1:]),axis=0)
    return min(range(6),key=lambda j:(-round(R[j],12),round(H[j],12),j))+1
def shared_desc(x):
    X=desc(x)[:,1:].copy();X[:,:,:7]*=.5;X[:,:,7:7*(1+x.shape[1])]*=.25
    return X
def shared(x,y,t):
    X=shared_desc(x);w=weights(t);a=y[:,0]
    P=np.c_[x,np.ones(len(x))];m={}
    for head,input_,label,v in [('p0',P,a,w),('r',X,y[:,1:],(1-a)*w/6),('h',X,1-y[:,1:],a*w/6)]:
        wt=np.broadcast_to(v[:,None],label.shape) if label.ndim==2 else v
        assert len(np.unique(label[wt>0]))==2
        m[head]=fit(input_,label,wt)[0]
    return m
def use_shared(x,m):
    X=shared_desc(x);p=expit(np.c_[x,np.ones(len(x))]@m['p0'])[:,None]
    r=np.c_[np.zeros(len(x)),expit(X@m['r'])]
    h=np.c_[np.zeros(len(x)),expit(X@m['h'])]
    R=(1-p)*r;H=p*h
    return dict(p0=p,r=r,h=h,R=R,H=H,pe=p+R-H,J=R-2*H)
def options(out):
    a,y,ws=data();p={};models={};start=time.perf_counter()
    for sc,sp,u,tr,te in splits(a):
        for f in ['Clock','Current','History','CurrentRGB','HistoryRGB','StateOnly','StateHistory']:
            x=features(a,tr,f,4);model=shared(x[tr],y[tr],a['task'][tr])
            key=f'{sc}|{sp}|Pool4_{f}|'
            for k,v in use_shared(x[te],model).items():
                if key+k not in p:p[key+k]=np.full((40,v.shape[1]),np.nan)
                p[key+k][te]=v
            for k,v in model.items():models[key+u+'|'+k]=v
    np.savez_compressed(out/'pool_oof.npz',**p);np.savez_compressed(out/'pool_models.npz',**models)
    return time.perf_counter()-start
def margin(s,m,d):
    best=np.argmax(np.round(s[:,1:],12),axis=1)+1 if m=='full' else np.full(len(s),6) if m=='z' else d
    return best,np.round(s[np.arange(len(s)),best]-s[:,0],12)
def nested(out):
    a,y,ws=data();t=a['task'];p=dict(np.load(ROOT/'v1b/oof.npz'))
    names=['Current','History','CurrentRGB','HistoryRGB'];goals=GOALS[:4];cache={}
    traces=[];choices=[];oof={};models={};innerraw={};start=time.perf_counter()
    for sc,sp,u,tr,te in splits(a):
        if sp!='task':continue
        innerdir=np.zeros(40,dtype=int);outerdir=np.full(len(te),proposal(y[tr],t[tr]))
        inner={(f,g):np.full((len(y),7),np.nan) for f in names for g in goals}
        for i in np.unique(t[tr]):
            itr=tr[t[tr]!=i];ite=tr[t[tr]==i]
            assert not set(te)&set(itr) and not set(t[te])&set(t[itr])
            innerdir[ite]=proposal(y[itr],t[itr])
            code=''.join(map(str,np.unique(t[itr])))
            for f in names:
                k=code+'_'+f
                if k not in cache:
                    x=features(a,itr,f)
                    m,_=train(x[itr],y[itr],t[itr])
                    for head,beta in m.items():models[k+'_'+head]=beta
                    # Keep transformed held features for reuse. No held labels passed.
                    cache[k]=(m,x)
                m,x=cache[k];val=infer(x[ite],m)
                for g in goals:inner[f,g][ite]=val[g]
        for (f,g),v in inner.items():innerraw[f'{sc}|{u}|{f}|{g}']=v[tr]
        for family in ['fixedZ','trainDir']:
            def emit(f,g,menu,q,eta,cvact):
                st=summary(y[tr],cvact)
                row=dict(scope=sc,outer_task=u,family=family,feature=f,loss=g,menu=menu,quantile=q,eta=float(eta),**st)
                traces.append(row);return row
            candidates=[emit('NOOP','none','none',0,0,np.zeros(len(tr),int))]
            for (f,g),s in inner.items():
                assert np.isfinite(s[tr]).all()
                for menu in ['full',('z' if family=='fixedZ' else 'trainDir')]:
                    best,gain=margin(s[tr],menu,innerdir[tr])
                    pos=gain[gain>0]
                    for q in [0,.5,.75]:
                        eta=np.quantile(pos,q) if len(pos) and q else 0.
                        candidates.append(emit(f,g,menu,q,eta,np.where(gain>eta,best,0)))
            win=max(candidates,key=lambda r:(r['U'],r['success'],-r['act']))
            choices.append({**win,'outer_proposal':A[outerdir[0]]})
            key=f'{sc}|task|Nested_{family}|Nested'
            if key not in oof:oof[key]=np.full((len(y),7),np.nan)
            if win['feature']=='NOOP':oof[key][te]=0
            else:
                sm=p[f"{sc}|task|{win['feature']}|{win['loss']}"][te]
                b,d=margin(sm,win['menu'],outerdir)
                z=np.zeros((len(te),7));z[np.arange(len(te)),b]=np.maximum(0.,d-win['eta'])
                oof[key][te]=z
                assert np.array_equal(pick(z,'full'),np.where(d>win['eta'],b,0))
    csvout(out/'inner_metrics.csv',traces);csvout(out/'selected.csv',choices)
    np.savez_compressed(out/'nested_oof.npz',**oof);np.savez_compressed(out/'inner_models.npz',**models);np.savez_compressed(out/'inner_oof.npz',**innerraw)
    return time.perf_counter()-start
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    write(out/'run.json',dict(pool_seconds=options(out),nested_seconds=nested(out)))
