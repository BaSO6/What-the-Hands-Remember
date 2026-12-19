"""Future offline M1-M6 comparison. Requires an exact OpenVLA replay receipt.
A successful replay is still a replay, never an on-path native acceptance."""
from shared import *
import projection,ablate
def loadkernels(src,a):
    receipt=json.loads((src/'receipt.json').read_text())
    assert receipt['status']=='EXACT_REPLAY_ONLY' and receipt['calls']==640 and receipt['n_input_pairs']==320
    checks=[json.loads(line) for line in (src/'checks.jsonl').read_text().splitlines()]
    assert [(r['world'],r['tick']) for r in checks]==[(w,t) for w,end in zip(a['world'],a['clock']) for t in range(end-7,end+1)]
    assert all(r['exact'] and len(r['cache_lengths'])==7 and (np.diff(r['cache_lengths'])==1).all() for r in checks)
    Z={}
    for i,w in enumerate(a['world']):
        p=src/(w+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['hashes'][w]
        with np.load(p,allow_pickle=False) as f:
            assert f['visual'].shape[:3]==(8,4,4)
            assert f['hidden'].shape[:2]==f['replay_k'].shape[:2]==f['replay_v'].shape[:2]==(8,7)
            for name in ['visual','hidden','replay_k','replay_v']:
                u=f[name].reshape(8,-1)
                assert np.isfinite(u).all()
                if i==0:Z[name]=np.empty((320,u.shape[1]),'float32')
                Z[name][8*i:8*i+8]=u
    def kernel(arr):
        K=np.zeros((320,320))
        for j in range(0,arr.shape[1],4096):
            V=arr[:,j:j+4096].astype('float64')
            K+=V@V.T
        assert np.isfinite(K).all() and K.trace()>0
        return K/K.trace()*320
    return kernel(Z['visual']),kernel(Z['hidden']),.5*(kernel(Z['replay_k'])+kernel(Z['replay_v']))
def sequences(a,K,tr,seed):
    v,h,kv=K
    # No hidden/KV from the current call goes to a selector. All see exactly
    # the same current observation with 16 pretrained visual components.
    idx=(8*tr[:,None]+np.arange(7)).ravel()
    vision=framepc(v,idx,16)
    joint=np.concatenate([a['proprio'],a['action'],vision],2)
    seq=standard(joint,joint[tr,:7].reshape(-1,32))
    x=torch.tensor(seq,dtype=torch.float32)
    task=np.eye(10)[a['task']];task[:,np.setdiff1d(range(10),np.unique(a['task'][tr]))]=0
    c=torch.tensor(np.c_[task,standard(a['clock'][:,None],a['clock'][tr,None])],dtype=torch.float32)
    rng=np.random.default_rng(seed);order=np.array([np.r_[rng.permutation(7),7] for _ in range(40)])
    seqs={'M1':x[:,[-1]],'M2':x,'M3':x[:,[-1]].expand(-1,8,-1),'M4':x[torch.arange(40)[:,None],torch.tensor(order)]}
    for name,k in [('M5',h),('M6',kv)]:
        feat=framepc(k,idx,8);extra=standard(feat,feat[tr,:7].reshape(-1,8))
        u=x.clone();u[:,:7,24:]=torch.tensor(extra[:,:7],dtype=u.dtype)
        seqs[name]=u
    assert all(torch.equal(t[:,-1],x[:,-1]) for t in seqs.values())
    return seqs,c,order
def run(src,out):
    a,Y,U=get();K=loadkernels(src,a);out.mkdir(exist_ok=False)
    dump(out/'origin.json',dict(mode='E1_EXACT_REPLAY_ONLY',native_accepted=False,source_sha=hashlib.sha256((src/'receipt.json').read_bytes()).hexdigest()))
    preds={};params={};frozen={n:{} for n in ['M2','M5','M6']};cost=[]
    for sc,t,seed,tr,te in folds(a):
        tag=f'{sc}_{t}_{seed}'
        seqs,c,order=sequences(a,K,tr,seed)
        for name,x in seqs.items():
            t0=time.perf_counter();v,h,net=fit(x,c,tr,Y[tr],seed)
            cost.append(dict(fold=tag,model=name,fit_s=time.perf_counter()-t0,parameters=sum(p.numel() for p in net.parameters())))
            preds.setdefault(f'{sc}_{seed}_{name}',np.full(Y.shape,np.nan))[te]=v[te]
            for k,v in net.state_dict().items():params[tag+'_'+name+'_'+k]=v.numpy()
            if name in frozen:
                f=frozen[name];f[tag+'_tr']=tr;f[tag+'_te']=te;f[tag+'_order']=order
                f[tag+'_x']=h[:,-2].copy();f[tag+'_current']=np.c_[x[:,-1].numpy(),c.numpy()]
    tab=[];log=[]
    for sc in ('all','no02'):
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for name in seqs:
            arr=np.stack([preds[f'{sc}_{sd}_{name}'][ix] for sd in SEEDS])
            for sd,scores in zip(SEEDS+['ensemble'],[*arr,arr.mean(0)]):
                m,w=report(a,Y,U,scores,ix,dict(scope=sc,model=name,seed=sd))
                tab.extend(m);log.extend(w)
    for label,data in [('metrics',tab),('worlds',log),('cost',cost)]:rows(out/(label+'.csv'),data)
    np.savez_compressed(out/'predictions.npz',**preds);np.savez_compressed(out/'models.npz',**params)
    for name,f in frozen.items():
        d=out/name;d.mkdir();fp=d/'frozen.npz';np.savez_compressed(fp,**f)
        dump(d/'run.json',dict(frozen_sha=hashlib.sha256(fp.read_bytes()).hexdigest(),source='EXACT_REPLAY_ONLY'))
        projection.run(d,d/'projection')
        ablate.run(d,d/'projection',d/'ablation')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
