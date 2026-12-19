"""Post-result control. Intervene at the existing GRU's t-1 hidden state, then
run the unchanged t step and W classifier. No model or threshold is trained."""
from projection import *
def run(out):
    start=time.perf_counter();out.mkdir(exist_ok=False);a,Y,U=get()
    h=Path('results/history');p=Path('results/projection')
    frame=dict(np.load(h/'frozen.npz'));hp=dict(np.load(h/'models.npz'));pp=dict(np.load(p/'models.npz'))
    org=dict(np.load(h/'predictions.npz'));preds={};maxdiff=0.;fullobs=[];stats=[]
    for sc,t,seed,tr,te in folds(a):
        name=f'{sc}_{t}_{seed}';net=Reader().double()
        net.load_state_dict({k:torch.tensor(hp[f'{name}_M2_'+k]).double() for k in net.state_dict()})
        net.eval();net.requires_grad_(False)
        x,c,gate,cut=align(frame,a,tr,name)
        u=torch.tensor(frame[name+'_x']).double()
        mean=u[tr].mean(0);scale=(u[tr]-mean).square().mean().sqrt()
        def score(hs):
            h0=mean+hs*scale
            with torch.no_grad():
                last=net.rec(c[te,None,:24],h0[None].contiguous())[1][0]
                return net.head(torch.cat([last,c[te,24:]],1)).sigmoid().numpy()
        v=score(x[te]);v0=org[f'{sc}_{seed}_M2'][te]
        maxdiff=max(maxdiff,float(np.max(abs(v-v0))))
        for m in ['full','z']:assert np.array_equal(actions(v,m),actions(v0,m))
        def put(typ,r,arr):
            key=f'{sc}_{seed}_{typ}_{r}'
            if key not in preds:preds[key]=np.full(Y.shape,np.nan)
            preds[key][te]=arr
        rng=torch.Generator().manual_seed(int(seed*100+t));rq=torch.linalg.qr(torch.randn((32,24,24),generator=rng,dtype=x.dtype)).Q
        for r in RANK:
            put('original',r,v)
            for method in ['Conditional','Global','PCA']:
                Q=torch.tensor(pp[f'{name}_{method}_{r}_Q'])
                keep=project(x[te],gate[te],Q);rest=x[te]-keep
                put('remove'+method,r,score(rest))
                if method=='Conditional':
                    put('keep',r,score(keep))
                    reset=score(rest+keep);assert abs(reset-v).max()<1e-10
                    put('restore',r,reset)
            for i in range(32):
                put(f'random{i:02}',r,score(x[te]-project(x[te],gate[te],rq[i,:,:r])))
    for sc in ['all','no02']:
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for r in RANK:
            for v in ['original','keep','removeConditional','removeGlobal','removePCA','restore']+[f'random{i:02}' for i in range(32)]:
                arr=np.stack([preds[f'{sc}_{sd}_{v}_{r}'][ix] for sd in SEEDS])
                for sd,y in zip(SEEDS+['ensemble'],[*arr,arr.mean(0)]):
                    z,obs=report(a,Y,U,y,ix,dict(scope=sc,variant=v,rank=r,seed=sd),not v.startswith('random'))
                    stats.extend(z);fullobs.extend(obs)
    rows(out/'metrics.csv',stats);rows(out/'worlds.csv',fullobs)
    np.savez_compressed(out/'predictions.npz',**preds)
    dump(out/'run.json',dict(original_max_diff=maxdiff,changed_original_choices=0,seconds=time.perf_counter()-start))
if __name__=='__main__':run(Path(sys.argv[1]))
