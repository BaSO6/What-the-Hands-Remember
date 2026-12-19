"""Isolate each step's realized change relative to the same native policy."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import measures as M
D=Path(__file__).resolve().parent
def audit():
    rows=[]; groups=[]
    for stage,n in [('dev',26),('fresh',18)]:
        M.here=D/stage
        for f in sorted((D/stage/'stress').glob('*.npz')):
            a=np.load(f);q=a['raw']/a['raw'].sum()
            dist=[cdist(x,x) for _,x,*r in M.observations(f.stem,'total',a['T'])]
            for j,k in enumerate(['y','z','rx','ry','rz','grip'],1):
                for m in ['fisher','transfer','equal','root']:
                    c=a['raw_cond'].copy();c[:,j]=a[m+'_cond'][:,j]
                    p=c.prod(1);v=p/p.sum()-q
                    rows.append(dict(stage=stage,world=f.stem,step=k,method=m,ed=np.mean([M.quad(v,d) for d in dist]),tv=abs(v).sum()/2))
        for k in ['y','z','rx','ry','rz','grip']:
            for m in ['fisher','transfer','equal','root']:
                sub=[r for r in rows if r['step']==k and r['stage']==stage and r['method']==m]
                assert len(sub)==n
                worst=max(sub,key=lambda r:r['ed'])
                groups.append(dict(stage=stage,step=k,method=m,ed=np.mean([r['ed'] for r in sub]),tv=np.mean([r['tv'] for r in sub]),worst=worst['world'],maximum=worst['ed']))
    M.save(D/'results/single.csv',rows)
    M.save(D/'results/single_means.csv',groups)
if __name__=='__main__':audit()
