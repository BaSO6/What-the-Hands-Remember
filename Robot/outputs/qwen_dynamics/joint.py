"""Exploratory cross-tab. Tests of equivalence are not implied by an arbitrary small cosine."""
from pathlib import Path
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent/'results'
g=pd.read_csv(r/'geometry.csv')
rows=[]
for tag in 'ABC':
    u=g[g.panel==tag].copy()
    u['top8']=u.groupby('k').abs_cos.rank(ascending=False,method='first')<=8
    z=pd.read_csv(r/f'optimizer_{tag}.csv').query("cycle==0 and rot==0 and opt=='adam' and k!=j")
    v=z.merge(u,on=['panel','k','j'],validate='m:1');assert len(v)==1984
    v['near']=v.cos.abs()<.05
    rows.append(v[['panel','seed','k','j','abs_cos','abs_dot','semantic','cos','grad','step1','adjusted','top8','near']])
f=pd.concat(rows)
f.to_csv(r/'joint.csv',index=False)
print(f.groupby(['panel','top8','near']).adjusted.agg(['size',lambda x:(x>0).mean(),lambda x:x.abs().mean()]).to_string())
