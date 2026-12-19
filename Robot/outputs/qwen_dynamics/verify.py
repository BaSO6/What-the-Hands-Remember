"""Independent archive checks; no writes."""
from pathlib import Path
import hashlib
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent;r=root/'results'
for f in ['plan.sha256','design_locked.sha256','followup_locked.sha256']:
    for line in (root/f).read_text().splitlines():
        h,p=line.split('  ',1);assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h
ranks=pd.read_csv(r/'ranks.csv')
old=pd.read_csv(root/'design/mechanism_ranks.csv').query('probe=="adjusted"')
def check(a,b,tol=1e-10):assert np.allclose(a,b,rtol=0,atol=tol)
z=np.load(r/'raw_vectors.npz')
for tag,prior in zip('ABC',['test','new','fresh']):
    if tag!='C':
        for k in ('abs_dot','semantic','abs_cos'):
            check(ranks.query('panel==@tag and predictor==@k').rho.values[0],old.query('split==@prior and predictor==@k').mean_rho.values[0])
    u=np.load(r/f'candidates_{tag}.npz')['values']
    assert u.shape==(2,32,5,32,16)
    check(z[f'{tag}_true'],u[:,:,0])
    n=z[f'{tag}_label']
    for k in ('source','anchor','target','control'):
        assert z[f'{tag}_'+k].shape[1:]==(2,5,4864)
    assert np.isfinite(u).all()
    x=pd.read_csv(r/f'activation_{tag}.csv')
    for i,key in enumerate(['intact','zero','sham','reflect','half']):
        part=x[x['mode']==key].sort_values(['seed','k','j'])
        check(part.strength,abs(u[:,:,i]).mean(-1).ravel())
        check(part.effect,u[:,:,i][:,:,np.arange(32),n].ravel())
    for k,blocks in [('trajectory',19),('blocks',1),('optimizer',6),('activation',5),('fd',3),('choices',10),('feedback',1)]:
        d=pd.read_csv(r/f'{k}_{tag}.csv')
        assert len(d)==2*32*32*blocks
        assert (d.groupby(['seed','k','j']).size()==blocks).all()
        assert np.isfinite(d.drop(columns='stock_error',errors='ignore').select_dtypes('number')).all().all()
    d=pd.read_csv(r/f'trajectory_{tag}.csv').query('step==16 and mode=="base"')
    check(d.fb-d.y,(d.fb-d.lin_replay)+(d.lin_replay-d.lin_ab)+(d.lin_ab-d.lin_W)+(d.lin_W-d.y))
    print(tag,'complete')
j=pd.read_csv(r/'joint.csv').query('near and top8')
print('near & top8',len(j),int((j.adjusted>0).sum()),int((j.adjusted<0).sum()))
u=pd.read_csv(r/'full.csv')
assert len(u)==64 and (u.live*u.cached>0).all()
print('full FP32 replay',u.abs_error.max())
print('OK')
