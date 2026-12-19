from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parent
ids=list(range(0,120,3))
truth=np.array([json.loads((R/'confirm/private'/f'{i:04}.json').read_text())['outcomes'] for i in ids])
rng=np.random.default_rng(62190723)
ix=rng.integers(0,40,(10000,40))
out={}
for name in ['gemma','qwen']:
    result={}
    for method,folder in [('full','reads'),('rgb_only','modality'),('state_only','modality')]:
        z=np.full((40,3,2,6),np.nan)
        raw=R/'confirm'/folder/f'{name}.jsonl'
        seen=set()
        for line in raw.read_text().splitlines():
            r=json.loads(line)
            if r['scene'] not in ids or r['method']!=method:continue
            key=(ids.index(r['scene']),r['k'],r['rotation'])
            assert key not in seen
            seen.add(key);z[key]=r['scores']
        assert np.isfinite(z).all()
        P=z.mean(2).argmax(2)
        result[method]=np.take_along_axis(truth,P[:,:,None],axis=2)[:,:,0]
    a=result['full']
    stats={}
    for meth,v in result.items():
        d=a-v
        stats[meth]=dict(success=int(v.sum()),n=120,by_family=[int(v[np.array(ids)%5==k].sum()) for k in range(5)],full_minus_pp=float(100*d.mean()),ci=(100*np.quantile(d[ix].mean((1,2)),[.025,.975])).tolist(),full_rescued=int((d==1).sum()),full_harmed=int((d==-1).sum()))
    out[name]=stats
(R/'P0_MODALITY_RESULTS.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
