"""Refit using only the two older language panels. No writes."""
import json
from pathlib import Path
from refit import fit_model
from check_platform import compare
import numpy as np
for m,archived in json.loads(Path("extension/fitted.json").read_text()).items():
    cv=fit_model(m)
    assert len(cv['cv'])==len(archived['cv'])
    for v,w in zip(cv['cv'],archived['cv']):
        assert (v['size'],v['c'])==(w['size'],w['c'])
        assert np.isclose(v['nll'],w['nll'],atol=1e-6,rtol=0)
    v,w=cv['best'],archived['best']
    assert (v['size'],v['c'])==(w['size'],w['c'])
    print('Re-fitted calibration',m,'features',w['size'],'penalty',w['c'],'absolute CV NLL error',abs(v['nll']-w['nll']))
