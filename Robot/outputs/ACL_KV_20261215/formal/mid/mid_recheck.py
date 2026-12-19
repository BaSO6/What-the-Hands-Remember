"""Numerical cross-check only. Recompute all choices without changing any fitted rule or score."""
from pathlib import Path
import numpy as np,hashlib,sys
p=Path('formal/mid')
file=Path('formal/mid_select.py')
expected=next(line.split()[0]for line in (p/'procedures.sha').read_text().splitlines() if line.endswith('  formal/mid_select.py'))
assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
body=file.read_text()
previous="assert np.allclose(guesses[k],alt['fit_idw_1'],atol=1.e-12,rtol=0.)"
assert body.count(previous)==1
logs=[]
def check(a,b):
    err=np.max(np.abs(a-b));unit=np.finfo(np.float64).eps*max(1.,float(np.abs(a).max()),float(np.abs(b).max()))
    assert np.isfinite(err) and err<=64*unit,(err,unit)
    logs.append((err,err/unit))
body=body.replace(previous,"check(guesses[k],alt['fit_idw_1'])").replace("dest=p/'selected'","dest=p/'verified_decisions'")
exec(compile(body,str(file),'exec'))
print('cross-checks',len(logs),np.max(logs,axis=0) if logs else [])

