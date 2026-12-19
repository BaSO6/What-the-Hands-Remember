"""Common 24D frozen ordinary-history reader; D regression for all E3 heads."""
from shared import *
NAMES=['PCA','Global','Conditional','Encoder','EncoderShared','Full']
def basis(X,rank):
    return torch.linalg.svd(X,full_matrices=False)[2][:rank].T
def design(x,c,gate):
    return torch.cat([c,gate[:,None],x*(1-gate[:,None]),x*gate[:,None]],1)
def project(x,gate,Q):
    if Q.ndim==2:return (x@Q)@Q.T
    return ((x[:,None]@Q[gate.long()])@Q[gate.long()].transpose(1,2))[:,0,:]
def align(frame,a,tr,tag):
    m=torch.tensor(frame[tag+'_x'],dtype=torch.float64)
    x=m-m[tr].mean(0);x=x/x[tr].square().mean().sqrt().clamp_min(1.e-8)
    c=torch.tensor(frame[tag+'_current'],dtype=torch.float64)
    gap=np.abs(a['proprio'][:,-1,-2]-a['proprio'][:,-1,-1]);cut=np.median(gap[tr])
    g=torch.tensor(gap>cut,dtype=torch.float64)
    assert g[tr].sum()>4 and (1-g[tr]).sum()>4
    return x,c,g,float(cut)
def fitD(x,c,g,target,method,r,seed):
    # Independent fits start with identical prediction heads. All have C + current
    # and two condition-selected history blocks, with equal exposed dimension 24.
    torch.manual_seed(seed)
    head=nn.Linear(design(x,c,g).shape[1],6,dtype=torch.float64)
    params=list(head.parameters());W=None
    pca=basis(x,r)
    if method in ('Global','Conditional','Encoder','EncoderShared'):
        if method=='Global':W=nn.Parameter(torch.randn(24,r,dtype=x.dtype)/np.sqrt(24))
        elif method=='EncoderShared':
            W=nn.Parameter(torch.randn(24,r,dtype=x.dtype)/np.sqrt(24))
            bias=nn.Parameter(torch.zeros(2,r,dtype=x.dtype))
            params.append(bias)
        else:W=nn.Parameter(torch.randn(2,24,r,dtype=x.dtype)/np.sqrt(24))
        params.append(W)
    def module(x,g):
        if method=='Full':return x,None
        if method=='EncoderShared':
            return nn.functional.pad(torch.tanh(x@W+bias[g.long()]),(0,24-r)),None
        if method=='Encoder':
            # Conventional nonlinear conditional encoder; pad r channels into common space.
            a=(x[:,None]@W[g.long()])[:,0]
            return nn.functional.pad(torch.tanh(a),(0,24-r)),None
        q=pca if method=='PCA' else torch.linalg.qr(W,mode='reduced').Q
        return project(x,g,q),q
    opt=torch.optim.AdamW(params,lr=.015,weight_decay=.01,foreach=False)
    for i in range(60):
        z,_=module(x,g);pred=head(design(z,c,g))
        loss=(pred-target).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    head.requires_grad_(False)
    with torch.no_grad():z,Q=module(x,g)
    result={'head':head.weight.detach().numpy(),'bias':head.bias.detach().numpy()}
    if method=='EncoderShared':result['bcond']=bias.detach().numpy()
    if W is not None:result['W']=W.detach().numpy()
    if Q is not None:result['Q']=Q.numpy()
    def apply(x,c,g):
        with torch.no_grad():
            z,_=module(x,g);s=head(design(z,c,g)).numpy()
            return np.c_[np.zeros(len(x)),s]
    return apply,result,sum(t.numel() for t in params)
def run(src,out):
    t0=time.perf_counter();out.mkdir(exist_ok=False)
    assert hashlib.sha256((src/'frozen.npz').read_bytes()).hexdigest()==json.loads((src/'run.json').read_text())['frozen_sha']
    frame=dict(np.load(src/'frozen.npz'));a,Y,U=get();scores={};params={};cost=[];nfit=0
    for sc,t,seed,tr,te in folds(a):
        tag=f'{sc}_{t}_{seed}';assert np.array_equal(tr,frame[tag+'_tr']) and np.array_equal(te,frame[tag+'_te'])
        x,c,g,cut=align(frame,a,tr,tag);target=torch.tensor(U[tr,1:],dtype=x.dtype)
        params[tag+'_cut']=np.array(cut);params[tag+'_gate']=g.numpy()
        for method in NAMES:
            for r in ([24] if method=='Full' else RANK):
                before=time.perf_counter()
                fun,model,npar=fitD(x[tr],c[tr],g[tr],target,method,r,seed)
                pred=fun(x[te],c[te],g[te]);nfit+=1
                assert np.isfinite(pred).all()
                key=f'{sc}_{seed}_{method}_{r}'
                if key not in scores:scores[key]=np.full(Y.shape,np.nan)
                scores[key][te]=pred
                for k,v in model.items():params[f'{tag}_{method}_{r}_{k}']=v
                frac=''
                if 'Q' in model:
                    q=torch.tensor(model['Q']);s=project(x[tr],g[tr],q)
                    frac=float(s.square().sum()/x[tr].square().sum())
                    assert np.allclose((q.transpose(-2,-1)@q).numpy(),np.eye(r),atol=1e-9)
                cost.append(dict(scope=sc,task=t,seed=seed,method=method,rank=r,train_energy=frac,train_gate1=int(g[tr].sum()),train_gate0=int((1-g[tr]).sum()),cut=cut,nparam=npar,fit_s=time.perf_counter()-before))
        for m in ['PCA','Global','Conditional']:
            assert np.max(abs(scores[f'{sc}_{seed}_{m}_24'][te]-scores[f'{sc}_{seed}_Full_24'][te]))<1.e-8
        if nfit%150==0:print(nfit,time.perf_counter()-t0,flush=True)
    metrics=[];log=[]
    for sc in ('all','no02'):
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for name in NAMES:
            for r in ([24] if name=='Full' else RANK):
                s=np.stack([scores[f'{sc}_{seed}_{name}_{r}'][ix] for seed in SEEDS])
                for sd,v in zip(SEEDS+['ensemble'],[*s,s.mean(0)]):
                    m,w=report(a,Y,U,v,ix,dict(scope=sc,method=name,rank=r,seed=sd))
                    metrics.extend(m);log.extend(w)
    for file,arr in [('metrics',metrics),('worlds',log),('cost',cost)]:rows(out/(file+'.csv'),arr)
    np.savez_compressed(out/'models.npz',**params);np.savez_compressed(out/'predictions.npz',**scores)
    dump(out/'run.json',dict(nfits=nfit,t_s=time.perf_counter()-t0,reader_sha256=hashlib.sha256((src/'frozen.npz').read_bytes()).hexdigest(),model_sha256=hashlib.sha256((out/'models.npz').read_bytes()).hexdigest()))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
