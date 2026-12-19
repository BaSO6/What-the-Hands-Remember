"""Replay every action with RGB on the old 112 solvable four-failure cases.

Additional renders are solely for mechanism measurements, never inputs to
fit a policy. The 4 previously recorded probes must agree bit for bit.
"""
from pathlib import Path
import json,sys,os,argparse,concurrent.futures
import numpy as np
from memory import read,digest

def cases():
    a,x=read('data/legacy.npz')
    y=np.load('data/legacy_y.npz')['y'].astype(bool)
    old=np.array(json.loads(Path('data/previous.json').read_text())['choices']).ravel()
    eligible=~np.take_along_axis(y,a,axis=1).any(1)&y.any(1)
    ids=np.where(eligible)[0]
    missed=~y[ids,old[ids]]
    assert len(ids)==112 and missed.sum()==31
    return ids,missed

def worker(w,n,previous,tmp):
    import physics as P
    ids,missed=cases()
    prev=Path(previous)/'confirm'
    root=Path(tmp)
    m,assets=P.build()
    q=P.homepose(m)
    ij=P.setup(m)
    P.BASE_MASS=m.body_mass[ij[0]].copy()
    P.BASE_INERTIA=m.body_inertia[ij[0]].copy()
    cid=m.camera('front').id
    m.cam_pos[cid]=[.98,0,.45]
    m.cam_fovy[cid]=43
    with np.load('references.npz') as z:
        refs={(k,a):z[f'{k}_{a}_0'] for k in range(3) for a in range(15)}
    cam=P.mj.Renderer(m,height=192,width=320)
    try:
        for i in ids[w::n].tolist():
            path=root/f'{i:04}.npz'
            if path.exists():continue
            j,k=divmod(i,3)
            rec=json.loads((prev/'private'/f'{j:04}.json').read_text())
            seen=json.loads((prev/'public'/f'{j:04}'/'rec.json').read_text())[k]
            given={s['action']:s['samples'] for s in seen}
            assert rec['i']==j and rec['seed']==62190819 and assets==rec['assets']
            s,phys,plan=P.setup_scene(m,q,62190819,j)
            assert digest(s.tobytes())==rec['checkpoint'] and phys==rec['phys']
            vals=[];traces=[]
            for a in range(15):
                tr,end,obs,frames=P.run(m,ij,s,refs[k,a],k,cam)
                old=rec['details'][k*15+a]
                assert (old['k'],old['a'])==(k,a)
                trhash=digest(tr.tobytes());endhash=digest(end.tobytes())
                assert trhash==old['trace'] and endhash==old['end']
                if a in given:assert given[a]==obs
                traces.append(np.frombuffer(bytes.fromhex(trhash+endhash),np.uint8).reshape(2,32))
                vals.append(obs)
            temp=path.with_suffix('.partial.npz')
            np.savez_compressed(temp,obs=np.array(vals,dtype='<f2'),hashes=np.array(traces))
            os.replace(temp,path)
            print(i,'complete',flush=True)
    finally:
        if hasattr(cam,'close'):cam.close()

def collect(tmp):
    ids,missed=cases()
    a,x=read('data/legacy.npz')
    old=np.load('branches/legacy.npz')['hashes']
    obs=[];hashes=[]
    for i in ids:
        with np.load(Path(tmp)/f'{i:04}.npz') as z:
            assert np.array_equal(z['obs'][a[i]],x[i])
            assert np.array_equal(z['hashes'],old[i])
            obs.append(z['obs']);hashes.append(z['hashes'])
    out=Path('audit/rendered112.npz')
    np.savez_compressed(out,ids=ids,missed=missed,samples=np.array(obs),hashes=np.array(hashes))
    print('verified 1680 trajectories and ends, 448 previously seen telemetry arrays',digest(out.read_bytes()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--previous',default='old')
    parser.add_argument('--tmp',default='logs/render112')
    args=parser.parse_args()
    Path(args.tmp).mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(worker,w,args.workers,args.previous,args.tmp) for w in range(args.workers)]
        for job in jobs:job.result()
    collect(args.tmp)
