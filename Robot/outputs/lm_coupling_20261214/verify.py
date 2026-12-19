from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
from safetensors import safe_open
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
def csv(p):return pd.read_csv(root/'results'/f'{p}.csv',float_precision='round_trip')
def load(p):return json.loads((root/p).read_text())
for l in ('design_locked.sha256','followup_locked.sha256','alias_locked.sha256'):
    for row in (root/l).read_text().splitlines():
        z,p=row.split('  ');assert sha(p)==z
for f in ['predictions_locked.json','forecasts_locked.json','extra_predictions_locked.json']:
    for p,z in load(f).items():assert sha('features/cache.safetensors' if p=='feature_sha256' else p)==z,p
assert load('extra_forecasts_locked.json')['f']==sha('results/extra_forecasts.csv')
assert load('swap_locked.json')=={'forecasts':sha('results/swap_forecasts.csv'),'script':sha('replicate_swap.py')}
D=load('design/facts.json');D.update(load('design/facts_extra.json'))
panels=('dev','test','new')
assert len({r['town'] for p in panels for r in D[p]})==24
assert len({r['place'] for p in panels for r in D[p]})==12
for p in panels:
    assert sorted(r['code'] for r in D[p])==sorted(list(range(16))*2)
    assert not {q for r in D[p] for q in r['probe']} & {q for r in D[p] for q in r['train']}
p=csv('predictions')
assert len(p)==73728 and p.isna().sum().sum()==0
g=csv('all_16step_full')
assert len(g)==16384 and not g.duplicated(['split','bal','seed','k','j','measure']).any()
obs=csv('context_contrasts')
k=['split','bal','seed','k','j','measure']
join=g.query('k!=j').merge(obs.rename(columns={'probe':'measure'}),on=k,validate='1:1')
assert len(join)==15872 and np.max(abs(join.y-join.true_effect))<1e-12
assert abs(p.fb_finite-p.fb_color-p.fb_symbol).max()<1e-11
assert abs(p.fb_finite-p.direct).max()<1e-11
assert len(csv('full_model_replay'))==384 and csv('full_model_replay').error.max()<1e-4
for panel in ['test','dev']:
    fd=csv('checks_extended_'+panel)
    assert len(fd)==12288 and fd.tree_difference.abs().max()<1e-10
    assert (fd.fd8-fd.ad).abs().max()<1e-5
for nm in ['adapters_test','adapters_dev','extra_adapters_dev','extra_adapters_new','swap_adapters']:
    with safe_open(root/'results'/(nm+'.safetensors'),framework='np') as z:
        assert len(z.keys())==(512 if nm=='extra_adapters_new' else 256)
        for t in z.keys():
            assert np.isfinite(z.get_tensor(t)).all()
m=csv('metrics')
for key,x in g.query('k!=j').groupby(['split','bal','measure']):
    split,bal,measure=key
    mm=m.query('step==16 and dose==1 and seed=="both" and split==@split and bal==@bal and measure==@measure')
    assert len(x)==1984
    for t in mm.itertuples():
        assert abs(abs(x[t.model]-x.y).mean()-t.mae)<1e-12
        if t.model!='zero':assert abs((x[t.model]*x.y>0).mean()-t.hit)<1e-12
print('All design locks and forecast hashes match. Targets, holdouts, finite differences, matrices, adapter tensors and outcome summaries checked.')
