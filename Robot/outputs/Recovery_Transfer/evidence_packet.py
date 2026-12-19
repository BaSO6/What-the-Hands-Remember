"""Fixed binary representation sufficient for the two specified readers.

The encoder uses only real historical measurements and control IDs. It takes no
target, predicted actions, policy, branch labels or training data. The adapter
constructs a feature-equivalent numeric table, NOT a replay or a sensor trace.
"""
import numpy as np
from action_model import canonical

MAGIC=b'RWH1\x01'
SIZE=554
FIELDS=['gap3','gap4','gap8','gap9','left3','right3','left4','right4',
        'min_finger9','max_of_min_fingers','peak_finger','u3','u4','u8','u9',
        'v3','v4','v5','v8','v9','min_v4to9','area9']

def pack(h):
    a,x=canonical(h)
    assert a.shape==(3,4) and x.shape==(3,4,10,11)
    assert np.isfinite(x).all() and (x[:,:,:,4:6]>=0).all()
    assert np.array_equal(x,x.astype('<f2').astype(float))
    assert (x[:,:,0,8:11]==x[:,0:1,0,8:11]).all()
    f=x[:,:,:,4:6]
    q=np.stack([x[:,:,i,3] for i in (3,4,8,9)]+
        [x[:,:,i,j] for i in (3,4) for j in (4,5)]+
        [f[:,:,9,:].min(2),f.min(3).max(2),f.max((2,3))]+
        [x[:,:,i,8] for i in (3,4,8,9)]+[x[:,:,i,9] for i in (3,4,5,8,9)]+
        [x[:,:,4:,9].min(2),x[:,:,9,10]],axis=2)
    assert q.shape==(3,4,len(FIELDS))
    b=MAGIC+bytes(a[:,1].tolist())+x[:,0,0,8:11].astype('<f2').tobytes()+q.astype('<f2').tobytes()
    assert len(b)==SIZE
    return b

def adapt(b):
    # Slots unrelated to the downstream features below have no physical meaning.
    assert len(b)==SIZE and b[:5]==MAGIC
    v=np.frombuffer(b,'u1',count=3,offset=5).astype(int)
    assert np.isin(v,[1,2,3,4]).all()
    a=np.stack([np.zeros(3,int),v,v+5,v+10],1)
    initial=np.frombuffer(b,'<f2',count=9,offset=8).reshape(3,1,3)
    q=np.frombuffer(b,'<f2',offset=26).reshape(3,4,len(FIELDS))
    x=np.zeros((3,4,10,11))
    x[:,:,0,8:11]=initial
    x[:,:,(3,4,8,9),3]=q[:,:,:4]
    x[:,:,3:5,4:6]=q[:,:,4:8].reshape(3,4,2,2)
    # Supply both recorded maxima at an otherwise unused index. The two
    # extrema need not occur at the same point in the measured trajectory.
    x[:,:,9,4:6]=q[:,:,8:9]
    x[:,:,1,4:6]=q[:,:,9:11]
    x[:,:,(3,4,8,9),8]=q[:,:,11:15]
    x[:,:,(3,4,5,8,9),9]=q[:,:,15:20]
    x[:,:,6:8,9]=q[:,:,20:21]
    x[:,:,9,10]=q[:,:,21]
    assert np.isfinite(x).all() and (x[:,:,1,4]<=x[:,:,1,5]).all()
    return a,x

def action_cache(choices):
    # Only applicable when a single policy and the three possible requests
    # are already known at write time.
    a=np.asarray(choices,int)
    assert a.shape==(3,) and np.isin(a,range(15)).all()
    return int(a[0]+15*a[1]+225*a[2]).to_bytes(2,'little')

def cache_action(code,slot):
    assert len(code)==2 and 0<=slot<3
    k=int.from_bytes(code,'little');assert k<15**3
    return (k//(15**slot))%15
