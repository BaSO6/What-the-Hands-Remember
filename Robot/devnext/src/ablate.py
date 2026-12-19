from projection import *
def run(hdir,pdir,out):
    out.mkdir(exist_ok=False);t0=time.perf_counter()
    cfg=json.loads((pdir/'run.json').read_text())
    assert hashlib.sha256((pdir/'models.npz').read_bytes()).hexdigest()==cfg['model_sha256']
    assert hashlib.sha256((hdir/'frozen.npz').read_bytes()).hexdigest()==cfg['reader_sha256']
    F=dict(np.load(hdir/'frozen.npz'));par=dict(np.load(pdir/'models.npz'))
    old=dict(np.load(pdir/'predictions.npz'));a,Y,U=get()
    scores={};energy=[];checks=[]
    for sc,t,seed,tr,te in folds(a):
        tag=f'{sc}_{t}_{seed}';x,c,g,cut=align(F,a,tr,tag)
        assert np.array_equal(g.numpy(),par[tag+'_gate'])
        W=torch.tensor(par[tag+'_Full_24_head']);b=torch.tensor(par[tag+'_Full_24_bias'])
        def readout(z):
            d=design(z,c[te],g[te])
            return np.column_stack([np.zeros(len(te)),(d@W.T+b).numpy()])
        def put(variant,r,val):
            key=f'{sc}_{seed}_{variant}_{r}'
            if key not in scores:scores[key]=np.full(Y.shape,np.nan)
            assert np.isnan(scores[key][te]).all()
            scores[key][te]=val
        original=readout(x[te]);assert np.allclose(original,old[f'{sc}_{seed}_Full_24'][te],rtol=0,atol=1.e-11)
        rng=torch.Generator().manual_seed(int(seed*100+t))
        rq=torch.linalg.qr(torch.randn((32,24,24),generator=rng,dtype=x.dtype)).Q
        for r in RANK:
            put('original',r,original)
            for method in ['Conditional','Global','PCA']:
                Q=torch.tensor(par[f'{tag}_{method}_{r}_Q'])
                keep=project(x,g,Q);rest=x-keep
                assert torch.max(abs((keep*rest).sum(1)))<1.e-9
                energy.append(dict(scope=sc,task=t,seed=seed,method=method,rank=r,train_fraction=float(keep[tr].square().sum()/x[tr].square().sum()),test_fraction=float(keep[te].square().sum()/x[te].square().sum())))
                put('remove'+method,r,readout(rest[te]))
                if method=='Conditional':
                    put('keep',r,readout(keep[te]));restore=readout(rest[te]+keep[te])
                    put('restore',r,restore)
                    err=float(abs(restore-original).max())
                    assert err<1.e-10 and np.array_equal(actions(restore,'full'),actions(original,'full'))
                    checks.append(err)
            for i in range(32):
                rand=project(x[te],g[te],rq[i,:,:r])
                put('random%02d'%i,r,readout(x[te]-rand))
    measures=[];worlds=[]
    for sc in ['all','no02']:
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for r in RANK:
            for v in ['original','keep','removeConditional','removeGlobal','removePCA','restore']+['random%02d'%i for i in range(32)]:
                stack=np.stack([scores[f'{sc}_{s}_{v}_{r}'][ix] for s in SEEDS])
                for seed,s in zip(SEEDS+['ensemble'],[*stack,stack.mean(0)]):
                    head=dict(scope=sc,variant=v,rank=r,seed=seed)
                    m,w=report(a,Y,U,s,ix,head,not v.startswith('random'))
                    measures.extend(m);worlds.extend(w)
    rows(out/'metrics.csv',measures);rows(out/'worlds.csv',worlds);rows(out/'energy.csv',energy)
    np.savez_compressed(out/'predictions.npz',**scores)
    dump(out/'run.json',dict(t_s=time.perf_counter()-t0,exact_choice_restores=len(checks),max_restore_err=max(checks),n_random=32))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
