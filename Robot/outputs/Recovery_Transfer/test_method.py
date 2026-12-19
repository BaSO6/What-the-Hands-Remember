"""Checks on development inputs and exact identities, independent of future outcomes."""
import numpy as np
import itertools
from pathlib import Path
from action_model import inputs,canonical,geometry,credit,conflict_weights,pairs,Reader
from memory import read

def verify(frozen=False):
    h=read('data/dev.npz')
    y=np.load('data/dev_y.npz')['y'].astype(float)
    q=Reader().fit(h,y)
    ref=q.choose(h)
    for p in itertools.permutations(range(4)):
        same=(h[0][:,p],h[1][:,p])
        assert (q.choose(same)==ref).all()
    # Decisions for one scene must not depend on other test scenes.
    assert np.array_equal(ref[:3],q.choose((h[0][:3],h[1][:3])))
    m=np.random.default_rng(767).normal(size=(40,15))
    c=m[:,:,None]-m[:,None,:]
    assert np.max(np.abs(sum(credit(c))-c))<1e-12
    assert len(pairs(True)[0])==90 and len(pairs(False)[0])==210
    t=np.array([[1,0,0],[0,1,0],[0,0,0],[1,1,0]],float)
    assert np.array_equal(conflict_weights(t,np.zeros(4),np.array([0]),np.array([1]))[:,0],[1,1,0,0])
    print('all permutations, scene isolation, controlled paths, disjoint set test: OK')
    if frozen:return
    import compare_dev as d
    import field_dev as f
    for split in ['dev','design','tuning']:
        hist,z=d.raw(split)
        for inv in [False,True]:
            x1,x2=inputs(hist,inv)
            assert np.allclose(x1,f.input_arrays(hist,inv),rtol=1e-7,atol=1e-7)
            assert np.allclose(x2,d.transform(hist,'local' if inv else 'basic'),rtol=1e-7,atol=1e-7)
        p=q.choose(hist)
        print(split,d.result(hist,z,p))
if __name__=='__main__':verify()
