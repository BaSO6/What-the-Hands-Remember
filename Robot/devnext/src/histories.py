from shared import *
def matches(a,Y,U,out):
    f=Path('input/observable_pairs.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(Path('input/prepare.json').read_text())['pairs_sha256']
    r=[]
    for rec in csv.DictReader(f.open()):
        i,j=[list(a['key']).index(rec[k]) for k in ['left','right']]
        pairs=[]
        for b,c in itertools.combinations(range(1,7),2):
            if (U[i,b]-U[i,c])*(U[j,b]-U[j,c])<0:pairs.append(A[b]+'/'+A[c])
        optimal=lambda k:set(np.flatnonzero(U[k]==U[k].max()))
        joint=len(optimal(i)&optimal(j))
        gap=U[i].max()+U[j].max()-(U[i]+U[j]).max()
        assert (gap>0)==(joint==0)
        r.append(dict(**rec,strict_reversals=len(pairs),direction_pairs=' '.join(pairs),best_left=' '.join(A[sorted(optimal(i))]),best_right=' '.join(A[sorted(optimal(j))]),joint_best=joint,gap_sum=gap))
    rows(out/'pairs.csv',r)
    for s in [r,[z for z in r if int(z['chosen'])]]:
        print('pairs,any reversal,disjoint',len(s),sum(z['strict_reversals']>0 for z in s),sum(z['joint_best']==0 for z in s))
def run(out):
    out.mkdir(exist_ok=False);start=time.perf_counter();a,Y,U=get();matches(a,Y,U,out)
    K=np.load('input/RGB_gram.npy');scores={};frozen={};params={};logs=[]
    for sc,t,seed,tr,te in folds(a):
        tag=f'{sc}_{t}_{seed}';z,c=inputs(a,K,tr)
        rng=np.random.default_rng(seed)
        order=np.array([np.r_[rng.permutation(7),7] for _ in range(40)])
        shuffled=z[torch.arange(40)[:,None],torch.tensor(order)]
        seqs=[z[:,[-1]],z,z[:,[-1]].expand(-1,8,-1),shuffled]
        frozen[tag+'_order']=order;frozen[tag+'_tr']=tr;frozen[tag+'_te']=te
        for name,seq in zip(['M1','M2','M3','M4'],seqs):
            tt=time.perf_counter();v,h,model=fit(seq,c,tr,Y[tr],seed)
            logs.append(dict(fold=tag,name=name,n_param=sum(x.numel() for x in model.parameters()),s=time.perf_counter()-tt))
            key=f'{sc}_{seed}_{name}'
            if key not in scores:scores[key]=np.full(Y.shape,np.nan)
            scores[key][te]=v[te]
            for k,x in model.state_dict().items():params[tag+'_'+name+'_'+k]=x.numpy()
            if name=='M2':
                frozen[tag+'_x']=h[:,-2].copy()
                frozen[tag+'_current']=np.c_[z[:,-1].numpy(),c.numpy()]
                # The t-1 readout is invariant to changing the current observation.
                with torch.no_grad():alt=model.rec(seq[:,:7])[0][:,-1].numpy()
                assert np.allclose(alt,h[:,-2],atol=1e-6,rtol=0)
    results=[];allworld=[]
    for sc in ['all','no02']:
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for name in ['M1','M2','M3','M4']:
            S=np.stack([scores[f'{sc}_{s}_{name}'][ix] for s in SEEDS])
            for s,v in zip(SEEDS+['ensemble'],[*S,S.mean(0)]):
                tab,obs=report(a,Y,U,v,ix,dict(scope=sc,model=name,seed=s))
                results.extend(tab);allworld.extend(obs)
    rows(out/'metrics.csv',results);rows(out/'worlds.csv',allworld);rows(out/'cost.csv',logs)
    for name,d in [('frozen',frozen),('models',params),('predictions',scores)]:np.savez_compressed(out/(name+'.npz'),**d)
    dump(out/'run.json',dict(nfits=len(logs),seconds=time.perf_counter()-start,frozen_sha=hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest(),torch=torch.__version__))
if __name__=='__main__':run(Path(sys.argv[1]))
