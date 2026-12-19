"""Audit saved physical branches using only Python and NumPy."""
import csv, sys, json, hashlib
from pathlib import Path
import numpy as np

def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))
def sha(b):return hashlib.sha256(b).hexdigest()
def code(a):return sha(a.tobytes())

def check(folder):
    spec=json.loads((folder/'summary.json').read_text())
    n=spec['count']
    ss=np.load(folder/'initial_states.npy',allow_pickle=False)
    assert len(ss)==len(set(map(code,ss)))==n
    for i,x in enumerate(read(folder/'calibration.csv')):
        assert int(x['scene'])==i and x['initial_sha256']==code(ss[i])
        assert x['frame_sha256']==sha((folder/'frames'/f'{i:03d}.png').read_bytes())
        assert float(x['L_u'])<320<float(x['R_u'])
    assert i+1==n
    rows=read(folder/'branches.csv')
    assert len(rows)==2*n
    traces=np.load(folder/'traces.npz',allow_pickle=False)
    controls=np.load(folder/'controls.npz',allow_pickle=False) if (folder/'controls.npz').is_file()else None
    result={'L':0,'R':0}
    forward={}
    for i,r in enumerate(rows):
        side=r['action']
        assert int(r['scene'])==i//2 and r['initial_sha256']==code(ss[i//2]) and side=='LR'[i%2]
        key=f'{i//2}_{side}'
        t=traces[key]
        assert t.shape==(2480,23) and np.isfinite(t).all() and code(t)==r['trace_sha256']
        if controls is not None:
            u=controls[key]
            assert code(u)==r['controls_sha256']
            qlim=[80]*5+[12]*2
            assert np.all(abs(u[:,:7])<=np.array(qlim)) if not int(r['limit_steps']) else True
        forward[key]=r
        for j,prefix in enumerate(('left','right')):
            a=t[:,3*j:3*j+3]; b=t[:,3*(1-j):3*(1-j)+3]
            z=(a[-300:,2]-a[0,2])*1000
            force=t[:,8:12].reshape(-1,2,2)
            theta=np.degrees(np.arccos(t[:,6:8].clip(-1,1)))
            drift=(np.linalg.norm(b-b[0],axis=1)*1000).max()
            ok=bool(z.min()>=60 and np.ptp(z)<=3 and theta[-300:,j].max()<15 and force[-300:,j,:].min()>=.2 and drift<=2 and theta[:,1-j].max()<2 and force[:,1-j].max()<.2)
            assert ok==bool(int(r[prefix+'_success']))
            if side=='LR'[j]:result[side]+=ok
    assert result==spec['successes']
    if spec['reverse_exact']:
        re=read(folder/'reverse.csv')
        assert len(re)==spec['reverse_exact']==2*n
        for i,r in enumerate(re):
            assert int(r['scene'])==i//2 and r['action']=='RL'[i%2]
            key=f"{r['scene']}_{r['action']}"
            for k in ['trace_sha256','controls_sha256']:
                assert r['reverse_'+k]==forward[key][k]
    if (folder/'open.csv').exists():
        neg=read(folder/'open.csv')
        assert len(neg)==2*n
        assert all(x['initial_sha256']==y['initial_sha256'] and x['action']==y['action']for x,y in zip(neg,rows))
        print('Open successes',sum(int(x['left_success'])+int(x['right_success'])for x in neg))
    print('PASS',n,result,'identical reverse traces',spec['reverse_exact'])

if __name__=='__main__':check(Path(sys.argv[1]if len(sys.argv)>1 else 'dev'))
