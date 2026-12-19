"""Independent scene-clustered paired scoring. Run after predictions are locked."""
import json, hashlib
from pathlib import Path
import numpy as np
import collections
import itertools

R=Path(__file__).resolve().parent
n=120
pr=R/'confirm/private';pu=R/'confirm/public';rr=R/'confirm/reads'
labels=[json.loads((pr/f'{i:04}.json').read_text()) for i in range(n)]
truth=np.array([x['outcomes'] for x in labels],int)
assert truth.shape==(n,3,6)
for i,x in enumerate(labels):
    assert x['i']==i and x['seed']==62190719
    assert hashlib.sha256(np.load(pr/f'{i:04}.npy').tobytes()).hexdigest()==x['checkpoint']
    assert len(x['details'])==18
    assert all(y['success']==truth[i,y['k'],y['a']] for y in x['details'])
oracle=truth.max(2)
modes=np.array([x['family']for x in labels])
methods={}
preds={}
cpu=json.loads((rr/'cpu.json').read_text())
assert len(cpu)==n*3 and len({(x['scene'],x['k'])for x in cpu})==n*3
for name in ['nominal','constant','state','geometry','ridge_tail','ridge_full']:
    P=np.empty((n,3),int)
    for x in cpu:P[x['scene'],x['k']]=x[name]
    preds[name]=P
for model in ['gemma','qwen']:
    f=rr/f'{model}.jsonl'
    raw=[json.loads(l)for l in f.read_text().splitlines()]
    assert len(raw)==n*3*3*2
    assert len({(r['scene'],r['k'],r['method'],r['rotation'])for r in raw})==len(raw)
    for name in ['tail','two','full']:
        z=np.empty((n,3,2,6))
        for r in raw:
            if r['method']==name:z[r['scene'],r['k'],r['rotation']]=r['scores']
        preds[model+'_'+name]=z.mean(2).argmax(2)
for key,p in preds.items():
    methods[key]=np.take_along_axis(truth,p[:,:,None],axis=2)[:,:,0]
rng=np.random.default_rng(62190722)
idx=rng.integers(0,n,(10000,n))
def compare(a,b):
    delta=a-b
    dist=delta[idx].mean((1,2))
    return dict(delta_pp=float(delta.mean()*100),ci_pp=(np.quantile(dist,[.025,.975])*100).tolist(),rescued=int((delta==1).sum()),harmed=int((delta==-1).sum()))
def row(a):
    return dict(total=int(a.sum()),denom=a.size,rate=float(a.mean()),per_family=[int(a[modes==j].sum())for j in range(5)])
result=dict(oracle=row(oracle),methods={k:row(v) for k,v in methods.items()},one_shot_all_targets={k:int(v.all(1).sum()) for k,v in methods.items()},history_peak_lift_ge60=sum(v['peak_lift_mm']>=60 for x in labels for v in x['hist']),full_vs_tail={k:compare(methods[k+'_full'],methods[k+'_tail']) for k in ['gemma','qwen']})
best=max(methods,key=lambda k:methods[k].sum())
result['best_nonoracle']=best;result['headroom_pp']=100*(oracle.mean()-methods[best].mean())
result['P0_pass']=any(v['delta_pp']>=5 and v['ci_pp'][0]>0 for v in result['full_vs_tail'].values())and result['headroom_pp']>=5
# Difference in correct choosing only feasible vs feasible and continuation control, all scenes.
result['scenes_with_any_recoverable_target']=int((oracle.sum(axis=1)>0).sum())
result['known_target_success_sets_counts']=dict(collections.Counter(map(str,truth.sum(2).ravel())))
result['baseline_vs_nominal']={k:compare(v,methods['nominal'])for k,v in methods.items()}
(R/'P0_RESULTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
