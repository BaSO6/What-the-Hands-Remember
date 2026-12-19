"""Post hoc only. Estimate matched changes in executed commands, plus the WF3 success comparisons."""
from focus_diagnose import read, write, suites
import numpy as np

uids = [f'{s}_{t}_{i:02}' for s in suites for t in range(10) for i in range(50)]
h = {(r['uid'],r['method']):r for r in read('diagnostic_records')}
f = {r['uid']:r for r in read('decisions')}
assert len(h)==6000 and len(f)==2000 and min(int(r['available_steps']) for r in h.values())>=5
def score(m,key):
    if key=='success':
        return np.array([int(f[i][m]) for i in uids])
    return np.array([int(int(h[i,m]['common_command_steps'])>=key) for i in uids])
rng=np.random.default_rng(20261217)
ids=np.hstack([rng.integers(10*j,10*j+10,(10000,10)) for j in range(4)])
rows=[]
for key in [1,5,'success']:
    for ref in (['WF3','KVQuant3'] if key!='success' else ['KVQuant3','full']):
        m='Correct3' if key!='success' else 'WF3'
        y=score(m,key)
        x=score(ref,key)
        d=y-x
        task=d.reshape(40,50).mean(1)
        l,u=np.quantile(task[ids].mean(1),[.025,.975])
        rows.append(dict(method=m,baseline=ref,metric='success' if key=='success' else f'exact_{key}_commands_vs_BF16',n=len(x),
            rate=y.mean(),baseline_rate=x.mean(),delta=d.mean(),low95=l,high95=u,improved=(d>0).sum(),tied=(d==0).sum(),declined=(d<0).sum(),
            tasks_up=(task>0).sum(),tasks_tied=(task==0).sum(),tasks_down=(task<0).sum()))
write('exploratory_effects',rows)
