"""Independent offline audit of all controls and endpoint decisions. No model inference."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
spec = json.loads((root/'method.lock').read_text())
z = np.load(root/'tail.npz',allow_pickle=False)
records = np.load(root/'trajectory.npz',allow_pickle=False)
q, velocity, tau = (records[k] for k in ('q','qvel','tau'))
assert q.shape == velocity.shape == (100,2751,7)
assert tau.shape == (100,2750,7)
assert (velocity[:,0] == 0).all()
assert (q[:,0] == spec['home']).all()
assert np.isfinite(q).all() and np.isfinite(velocity).all() and np.isfinite(tau).all()
assert np.array_equal(q[:,-51:], z['q'])
assert np.allclose(z['time'],np.arange(2700,2751)*.002)
lo,hi = np.asarray(spec['limits']).T
min_t,max_t = np.asarray(spec['ctrl_limits']).T
assert (tau>=min_t).all() and (tau<=max_t).all()
valid = ((q>=lo)&(q<=hi)).all((1,2)) & ~(z['warning_counts']>0).any(1)
assert np.array_equal(valid,z['valid'])
assert np.array_equal(np.clip(z['target_q'].astype(float),lo+.005,hi-.005),z['command_q'])
# Independent orientation angle from the skew part and trace of R_target^T R_actual.
out=np.zeros((100,100),dtype=bool)
r,x,t = z['rotation'],z['xyz'],z['target_q']
for j,(p,b) in enumerate(zip(z['target_xyz'],z['target_rotation'])):
    mat=b.T@r
    sin2=np.linalg.norm(mat-mat.swapaxes(-1,-2),axis=(-2,-1))/np.sqrt(2)
    cos2=np.trace(mat,axis1=-2,axis2=-1)-1
    angle=np.arctan2(sin2,cos2)
    step_ok=(angle<=np.pi/12)&(((x-p)**2).sum(-1)<=.03**2)&(((q[:,-51:]-t[j])**2).sum(-1)<=7*.10**2)
    out[:,j]=valid&step_ok.all(1)
assert np.array_equal(out,np.load(root/'endpoint.npy'))
print('PASS 100 trajectories, 275000 control vectors and 10000 decisions.')
