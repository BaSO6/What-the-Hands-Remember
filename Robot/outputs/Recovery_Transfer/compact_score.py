"""Paired, block-stratified, scene-grouped scoring for the lower-compute reader."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np

plan=json.loads(Path('compact/plan.json').read_text())
M=plan['main'];B=plan['baseline']
keys=[M,B]+plan['secondary']+plan['descriptive']

def grab(tag,n,seed,dry):
    name=Path('compact/updated' if dry else 'compact/predictions')/(tag+'.npz')
    p=dict(np.load(name))
    public=np.load('data/'+tag+'.npz')
    yfile=np.load(f'data/{tag}_y.npz')
    assert np.array_equal(public['sha256'],p['sealed_sha256'])
    assert int(yfile['seed'])==seed and len(yfile['y'])==n*3
    y=yfile['y'].astype(bool);a=public['actions'];i=np.arange(len(y))
    assert np.array_equal(p['instruction_id'],(i//3*7+i%3*5)%12)
    assert p['legal'].shape==(3*n,9)
    assert (np.diff(np.sort(p['legal'],axis=1),axis=1)>0).all()
    for key in [M,B]:
        assert (p[key+'_scores'].argmax(1)==p[key]).all()
    assert (p[M+'_scores']>=0).sum()==9*len(y)
    for key in [M,'no_W','no_A','no_I','nearby','plain']:
        assert (p[key][:,None]==p['legal']).any(1).all()
    wins={k:y[i,p[k]] for k in keys if k not in ('oracle','cover')}
    wins['oracle']=y.any(1)
    wins['cover']=np.take_along_axis(y,p['legal'],1).any(1)
    failed=~np.take_along_axis(y,a,1).any(1)
    return tag,n,p,y,a,wins,failed

def counts(w,m):
    results={'n':int(m.sum())}
    for k in keys:
        good=w[k]&m
        extra=int((w[M]&m&~w[k]).sum());lost=int((~w[M]&good).sum())
        results[k]=dict(hits=int(good.sum()),gains=extra,harms=lost,
                   pp=round(100*(extra-lost)/results['n'],6))
    return results

def bootstrap(w,failed,reps,sizes):
    rng=np.random.default_rng(plan['bootstrap_seed'])
    p=[B]+plan['secondary']+['full6000','flat200','simple_slow','nearest4','tiny195']
    mat=np.column_stack([w[M].astype(int)-w[k] for k in p])
    x=np.column_stack([mat,failed,mat*failed[:,None]]).reshape(sum(sizes),3,-1).sum(1).astype(float)
    sums=np.zeros((reps,x.shape[1]))
    for j in range(0,reps,128):
        n=min(128,reps-j);offset=0
        for size in sizes:
            rows=rng.integers(0,size,size=(n,size))+size*np.arange(n)[:,None]
            ct=np.bincount(rows.ravel(),minlength=n*size).reshape(n,size)
            sums[j:j+n]+=ct@x[offset:offset+size]
            offset+=size
    n=len(p)
    values={'all':100*sums[:,:n]/len(failed),
            'failed':100*sums[:,n+1:]/sums[:,n,None]}
    out={}
    for key,arr in values.items():
        block=out[key]={}
        for j,name in enumerate(p):
            ci=np.quantile(arr[:,j],[.025,.975],method='linear')
            z=block[name]={'ci95':np.round(ci,6).tolist()}
            if name==B or (name in plan['secondary'] and key=='all'):
                alpha=(plan['alpha_primary']/2 if name==B else plan['alpha_secondary']/len(plan['secondary']))
                lower=float(np.quantile(arr[:,j],alpha,method='linear'))
                z.update(lower=round(lower,6),positive=lower>0,above_five=lower>=5-1e-12)
    return out

def run(dry):
    blocks=plan['excluded'][:1] if dry else plan['blocks']
    seen=set();pack=set();assets=set()
    for tag,n,seed in [plan['train']]+([] if dry else plan['excluded'])+blocks:
        h=np.load('data/'+tag+'.npz')['sha256']
        y=np.load('data/'+tag+'_y.npz')
        sha=y['checkpoint']
        assert int(y['seed'])==seed
        assert len(set(h))==len(set(sha))==n and not (seen&set(sha) or pack&set(h))
        seen.update(sha);pack.update(h);assets.add(str(y['assets']))
    assert len(assets)==1
    data=[grab(*b,dry) for b in blocks]
    group=np.concatenate([e[-1] for e in data])
    wins={k:np.concatenate([e[-2][k] for e in data]) for k in keys}
    cost={}
    for k in [B,M]:
        z=np.stack([e[2]['cost_'+k] for e in data])
        assert (z==z[0]).all()
        visits=np.concatenate([e[2]['visits_'+k] for e in data])
        cost[k]=dict(zip(('trees','traversals','nodes','tree_bytes'),z[0].astype(int).tolist()))
        cost[k].update(mean_visits=round(float(visits.mean()),6),p95_visits=float(np.quantile(visits,.95)),
                       max_visits=int(visits.max()),sum_visits=int(visits.sum()))
    efficiency=all(cost[M][k]<=cost[B][k] for k in ('traversals','nodes','tree_bytes','sum_visits'))
    out=Path('compact/dry' if dry else 'compact/results')
    out.mkdir(parents=True,exist_ok=True)
    allrows={k:counts(wins,m) for k,m in [('all',np.ones(len(group),bool)),('failed',group),('prior',~group),
        ('failed_solvable',group&wins['oracle'])]}
    per={z[0]:dict(all=counts(z[-2],np.ones(len(z[-1]),bool)),failed=counts(z[-2],z[-1])) for z in data}
    ci=bootstrap(wins,group,1000 if dry else plan['reps'],[b[1] for b in blocks])
    passed=all(allrows[k][B]['pp']>=5 and ci[k][B]['positive'] for k in plan['primary_masks'])
    lower=all(ci[k][B]['above_five'] for k in plan['primary_masks'])
    gate=dict(dry=dry,budget=efficiency,engineering=passed and efficiency,
           at_least_five=lower and efficiency,secondary={k:ci['all'][k]['positive'] for k in plan['secondary']})
    for file,d in [('counts',allrows),('blocks',per),('cost',cost),('intervals',ci),('gate',gate)]:
        (out/(file+'.json')).write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    with (out/'paired.csv').open('w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        actions=[k for k in keys if k not in ('oracle','cover')]
        wr.writerow(['block','scene','slot','tried','successful','legal','failed',*actions,'original_visits','compact_visits'])
        ints=lambda a:' '.join(map(str,a))
        for tag,n,p,y,a,w,fail in data:
            for i in range(len(y)):
                wr.writerow([tag,i//3,i%3,ints(a[i]),ints(np.flatnonzero(y[i])),ints(p['legal'][i]),int(fail[i]),
                    *[p[k][i] for k in actions],p['visits_original'][i],p['visits_compact'][i]])
    print(gate)
    for k in plan['primary_masks']:print(k,allrows[k][B],allrows[k][M],ci[k][B])

if __name__=='__main__':
    assert sys.argv[1:] in ([],['--dry'])
    run(bool(sys.argv[1:]))
