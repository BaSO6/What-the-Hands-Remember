"""Offline scoring, no dynamics library or camera data required."""
import json, hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(row):
    t,q,x,r=[row[k] for k in ('time','q','xyz','rotation')]
    a,b,c=[row[k] for k in ('target_q','target_xyz','target_rotation')]
    assert t.shape==(51,) and np.max(abs(np.diff(t)-.002))<1e-12 and np.isclose(t[-1]-t[0],.100)
    n=q.shape[0]
    assert q.shape==(n,51,7) and x.shape==(n,51,3) and r.shape==(n,51,3,3)
    assert a.shape==(n,7) and b.shape==(n,3) and c.shape==(n,3,3)
    assert all(np.isfinite(z).all() for z in (a,b,c,q,x,r))
    for rot in (c,r):
        assert np.max(np.abs(np.linalg.det(rot)-1)) < 1e-8
        assert np.max(np.abs(rot@rot.swapaxes(-1,-2)-np.eye(3)))<1e-8
    # Row = executed action. Column = requested target.
    xyz=np.linalg.norm(x[:,None]-b[None,:,None],axis=-1).max(2)
    trace=np.einsum('itkl,jkl->ijt',r,c)
    angle=np.rad2deg(np.arccos(np.clip((trace-1)/2,-1,1))).max(2)
    rms=np.sqrt(np.mean((q[:,None]-a[None,:,None])**2,axis=-1)).max(2)
    ok=((xyz<=.030)&(angle<=15.)&(rms<=.1)&row['valid'][:,None])
    return ok,dict(position_m=xyz,geodesic_deg=angle,joint_rms_rad=rms)
def audit():
    a=np.load(HERE/'tail.npz',allow_pickle=False)
    assert np.array_equal(a['id'],np.arange(100))
    assert np.array_equal(a['frame'],(a['length']-1)*4//5)
    assert a['target_q'].dtype==np.float32
    ok,errors=score(a)
    # Arithmetic is float64 for dynamics, measured inputs retain source precision.
    assert np.array_equal(ok,np.load(HERE/'endpoint.npy',allow_pickle=False))
    with np.load(HERE/'worst.npz',allow_pickle=False) as w:
        for key,arr in errors.items(): np.testing.assert_allclose(w[key],arr,rtol=1e-9,atol=3e-6)
    doc=json.loads((HERE/'audit.json').read_text())
    for name,digest in doc['sha256'].items():assert sha(HERE/name)==digest,name
    print('PASS',ok.shape,'diagonal',ok.trace(),'off_diagonal',ok.sum()-ok.trace(),flush=True)
if __name__=='__main__':audit()
