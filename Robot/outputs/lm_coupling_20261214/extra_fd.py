"""Supplemental FD convergence check, all design points and both panels unchanged."""
from core import *
import pandas as pd
for split in ('dev','test'):
    rows=[]
    pan=Panel(split)
    cx=pd.read_csv(RES/f'checks_{split}.csv',float_precision='round_trip')
    for seed in P['seeds']:
        for i in range(32):
            p0=pan.n0[i]
            dp=pan.n1[i]-p0
            for e in [1e-7,1e-8]:
                plus,minus=[train_endpoint(pan,i,seed,p0+e*sign*dp)[0] for sign in (1,-1)]
                for s in P['budgets']:
                    fd=(plus[s]-minus[s])/(2*e)
                    for q,mode in enumerate(('raw','adjusted')):
                        for j in range(32):
                            rows.append(dict(seed=seed,k=i,j=j,step=s,measure=mode,eps=e,fd=float(fd[q,j])))
    extra=pd.DataFrame(rows).pivot(index=['seed','k','j','step','measure'],columns='eps',values='fd').reset_index().rename(columns={1e-7:'fd7',1e-8:'fd8'})
    x=cx.merge(extra,how='left',on=['seed','k','j','step','measure'],validate='1:1')
    assert x.notna().all().all()
    x.to_csv(RES/f'checks_extended_{split}.csv',index=False)
    for k in ['fd5','fd6','fd7','fd8']:
        print(split,k,'mean max',np.abs(x[k]-x.ad).mean(),np.abs(x[k]-x.ad).max())
