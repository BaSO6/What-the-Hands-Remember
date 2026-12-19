import numpy as np,csv
from pathlib import Path
def store(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pair(a,b,t):
    diff=b-a
    by=np.array([diff[t==task].mean() for task in np.unique(t)])
    draws=np.random.default_rng(1729).choice(by,(50000,len(by)))
    lo,hi=np.quantile(draws.mean(1),[.025,.975])
    return dict(mean=a.mean(),other=b.mean(),reduction=100*diff.mean()/b.mean(),delta=diff.mean(),lo=lo,hi=hi,
        wins=sum(diff>0),ties=sum(diff==0),losses=sum(diff<0),tasks=sum(by>0),
        worst_LOTO=(by.sum()-by.max())/(len(by)-1),omit_two=np.sort(diff)[:-2].mean())
