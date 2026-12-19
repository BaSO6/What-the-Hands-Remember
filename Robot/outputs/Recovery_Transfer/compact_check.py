"""Check the entire compressed prediction bundle by locally recomputing its arrays."""
import sys,json
from pathlib import Path
import numpy as np
from memory import read
from compact_predict import build,forbid_outcomes

def verify(tag):
    sys.addaudithook(forbid_outcomes)
    f=Path('compact/predictions')/(tag+'.npz')
    pred=dict(np.load(f))
    pub=Path('data')/(tag+'.npz')
    h=read(pub)
    q=build(h);n=len(h[0])
    q['instruction_id']=np.array([(i//3*7+i%3*5)%12 for i in range(n)],dtype='u1')
    q['sealed_sha256']=np.load(pub)['sha256']
    assert set(q)==set(pred)
    log={k:int(np.count_nonzero(q[k]!=pred[k])) for k in q}
    print(tag,n,json.dumps(log,sort_keys=True))
    for k in q:
        if q[k].dtype.kind=='f':
            assert np.allclose(q[k],pred[k],rtol=0,atol=1.e-12),k
        else:assert np.array_equal(q[k],pred[k]),k

if __name__=='__main__':verify(sys.argv[1])
