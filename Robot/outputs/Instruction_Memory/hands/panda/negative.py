"""Negative test. Reuse the exact saved states; only prevent finger closure."""
from panda import build,homepose,recipe,simulate,metrics,writecsv,sh
from pathlib import Path
import sys,json,numpy as np
root=Path(sys.argv[1])
m,hashes=build()
assert hashes==json.loads((root/'summary.json').read_text())['input_hashes']
q=homepose(m)
policies={a:recipe(m,q,a,shut=False)for a in 'LR'}
with np.load(root/'references.npz')as refs:
    for a in 'LR':
        assert np.array_equal(refs[a][:,:-1],policies[a][:,:-1])
rows=[]
for i,s in enumerate(np.load(root/'initial_states.npy')):
    for a in 'LR':
        tr,u,_=simulate(m,s,policies[a])
        info=metrics(tr)
        rows.append(dict(scene=i,action=a,initial_sha256=sh(s.tobytes()),trace_sha256=sh(tr.tobytes()),controls_sha256=sh(u.tobytes()),**info))
    if not (i+1)%10:print(i+1)
writecsv(root/'open.csv',rows)
print('No closure, total successes',sum(r['left_success']+r['right_success'] for r in rows),'of',len(rows))
