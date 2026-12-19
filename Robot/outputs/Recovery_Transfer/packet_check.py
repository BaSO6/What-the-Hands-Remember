"""Test a write-before-request binary packet using no evaluation labels.

Pass --second only after the second prediction commitments have been released.
The optional .bin files are concatenations of fixed-size packets, in scene order.
"""
from pathlib import Path
import argparse,json,sys,itertools
import numpy as np
from evidence_packet import SIZE,pack,adapt,action_cache,cache_action
from memory import read,digest
from predict import forbid_outcomes
import action_model as M
import compact_policy as C

def join(histories):
    return tuple(np.concatenate(x,axis=0) for x in zip(*histories))

def check(tag,first,second,dest,binary):
    h=read('data/'+tag+'.npz')
    n=len(h[0])//3
    packets=[pack(tuple(f[3*i:3*i+3] for f in h)) for i in range(n)]
    blob=b''.join(packets)
    assert len(blob)==n*SIZE
    if binary:
        f=dest/(tag+'.bin');f.write_bytes(blob);blob=f.read_bytes()
    # Decode from only the bytes above. No original samples are passed to adapt.
    g=join([adapt(blob[SIZE*i:SIZE*(i+1)]) for i in range(n)])
    X,E=M.inputs(h,True);Y,F=M.inputs(g,True)
    U=C.features(h);V=C.features(g)
    assert all(np.array_equal(x,y) for x,y in ((X,Y),(E,F),(U,V),(C.indices(h),C.indices(g))))
    choices={}
    for name,reader in [('full6000',first),('compact',second)]:
        def choose(z):
            return np.concatenate([reader.choose(tuple(x[i:i+900] for x in z)) for i in range(0,3*n,900)])
        a=choose(h); b=choose(g)
        assert np.array_equal(a,b)
        cache=b''.join(action_cache(z) for z in a.reshape(n,3))
        assert all(cache_action(cache[2*i:2*i+2],j)==a[3*i+j] for i in range(n) for j in range(3))
        verified=None
        if tag in ('indigo','ochre') and name=='full6000':
            verified='predictions/'+tag+'.npz'
            assert np.array_equal(b,np.load(verified)['W1I1A1'])
        if tag in ('jade','coral'):
            verified='compact/predictions/'+tag+'.npz'
            assert np.array_equal(b,np.load(verified)[name])
        choices[name]=dict(choices_sha256=digest(a.astype('u1').tobytes()),action_changes=int((a!=b).sum()),
                        committed=verified,cache_sha256=digest(cache))
    q=dict(scenes=n,requests=3*n,bytes=SIZE,packet_sha256=digest(blob),
           feature_values_checked={k:v.size for k,v in [('direct',X),('contrast',E),('compact',U)]},
           differing_features=0,readers=choices)
    (dest/(tag+'.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    print(tag,n,choices['full6000']['action_changes'],choices['compact']['action_changes'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--second',action='store_true')
    p.add_argument('--binary',action='store_true')
    p.add_argument('--out',type=Path,default=Path('packets'))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    sys.addaudithook(forbid_outcomes)
    for row in itertools.product(range(15),repeat=3):
        assert tuple(cache_action(action_cache(row),j) for j in range(3))==row
    train=read('data/dev.npz');Y=np.load('data/dev_y.npz')['y'].astype(float)
    first=M.Reader().fit(train,Y);second=C.Compact().fit(train,Y)
    for tag in (['jade','coral'] if a.second else ['dev','legacy','design','tuning','indigo','ochre']):
        check(tag,first,second,a.out,a.binary)
