"""Independent trajectory & archive audit. Read test blocks only after scoring."""
from pathlib import Path
import sys, json, hashlib, math, argparse
import numpy as np
from memory import seal,digest,unpack,read

def verify_all(folder,code,seed,n):
    a,x=read(f'data/{code}.npz')
    s=np.load(f'data/{code}.npz')['sha256'].astype(str)
    y=np.load(f'data/{code}_y.npz',allow_pickle=False)
    assert len(s)==n==len(a)//3
    assert seed==int(y['seed'])
    folder=Path(folder)
    delta=0.
    fdelta=0.
    ids=[];traces=[];n_tried=0
    for i in range(n):
        pub=folder/'public'/f'{i:04}'
        rec=seal(pub)
        assert digest(rec)==s[i]
        for k,(u,z) in enumerate(unpack(rec)):
            assert np.array_equal(a[i*3+k],u)
            assert np.array_equal(x[i*3+k],z)
        d=json.loads((folder/'private'/f'{i:04}.json').read_text())
        assert d['i']==i and d['seed']==seed
        sid=digest(np.load(folder/'private'/f'{i:04}.npy').tobytes())
        assert sid==d['checkpoint']==y['checkpoint'][i].decode()
        assert d['assets']==json.loads(str(y['assets']))
        ids.append(sid)
        lookup={(r['k'],r['a']):r for r in d['details']}
        assert len(lookup)==45
        for r in d['details']:
            k,u=r['k'],r['a']
            traces.append(r['trace']+r['end'])
            assert int(r['success'])==d['outcomes'][k][u]==y['y'][i*3+k,u]
            if r['success']:
                assert r['lift']>=60 and r['tilt']<15 and r['force']>=.2 and r['to_others']<=2 and r['other_force']<.2
        for k in range(3):
            seq=[r for r in d['past'] if r['k']==k]
            assert len(seq)==4
            assert np.array_equal(a[i*3+k],[r['a'] for r in seq])
            assert int(y['slips'][i*3+k])==sum(h['slip'] for h in seq)
            for r in seq:
                chk=lookup[k,r['a']]
                delta=max(delta,abs(r['hold_mm']-chk['lift']))
                fdelta=max(fdelta,abs(r['max_force']-chk['max_force']))
                n_tried+=1
    assert len(set(ids))==n and digest(''.join(traces).encode())==str(y['trace_digest'])
    assert delta<1.e-7 and fdelta<1.e-7
    return dict(name=code,seed=seed,checkpoints=n,archive_hashes=n,branches=n*45,attempts_rechecked=n_tried,
                max_hold_difference_mm=delta,max_peak_force_difference_N=fdelta,
                trace_end_digest=str(y['trace_digest']))

def replay(w):
    # Repeat the actual physics rather than reloading stored outcomes.
    folder,seed,i=w
    import physics as P
    m,assets=P.build()
    q=P.homepose(m)
    idx=P.setup(m)
    P.BASE_MASS=m.body_mass[idx[0]].copy()
    P.BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id
    m.cam_pos[cid]=[.98,0,.45]
    m.cam_fovy[cid]=43
    cam=P.mj.Renderer(m,height=192,width=320)
    try:
        d=json.loads((Path(folder)/'private'/f'{i:04}.json').read_text())
        assert d['seed']==seed and assets==d['assets']
        s,phys,probes=P.setup_scene(m,q,seed,i)
        assert P.sh(s.tobytes())==d['checkpoint'] and phys==d['phys']
        assert probes==[(p['k'],p['a']) for p in d['past']]
        lookup={(t['k'],t['a']):t for t in d['details']}
        pub=Path(folder)/'public'/f'{i:04}'
        hist=json.loads((pub/'rec.json').read_text())
        nprobes=[0]*3
        with np.load('references.npz') as refs:
            for k,a in probes:
                tr,end,obs,frames=P.run(m,idx,s,refs[f'{k}_{a}_0'],k,cam)
                assert P.sh(tr.tobytes())==lookup[k,a]['trace']
                assert P.sh(end.tobytes())==lookup[k,a]['end']
                j=nprobes[k];nprobes[k]+=1
                assert hist[k][j]['action']==a and hist[k][j]['samples']==obs
                assert (pub/f'{k}_{j}.jpg').read_bytes()==P.packet(frames)
            for k in range(3):
                for a in range(15):
                    tr,end,_,_=P.run(m,idx,s,refs[f'{k}_{a}_0'],k)
                    m0=lookup[k,a]
                    assert P.sh(tr.tobytes())==m0['trace'] and P.sh(end.tobytes())==m0['end']
                    m1=P.metrics(tr)[k]
                    assert all(float(x)==m0[name] for name,x in m1.items())
    finally:
        if hasattr(cam,'close'):cam.close()
    return dict(scene=int(i),checkpoint=d['checkpoint'],verified_probes=12,verified_branches=45)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder');ap.add_argument('name')
    ap.add_argument('seed',type=int);ap.add_argument('n',type=int)
    ap.add_argument('--number',type=int,default=0);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--output',default='validation')
    args=ap.parse_args()
    check=verify_all(args.folder,args.name,args.seed,args.n)
    print(check,flush=True)
    ids=np.random.default_rng([args.seed,71813]).choice(args.n,size=args.number,replace=False)
    jobs=[(args.folder,args.seed,int(i)) for i in sorted(ids)]
    if len(jobs):
        from multiprocessing import get_context
        with get_context('spawn').Pool(args.workers) as pool:
            check['replays']=pool.map(replay,jobs)
        print('Replayed',len(jobs),'complete fixtures',flush=True)
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    (out/(args.name+'_physics.json')).write_text(json.dumps(check,indent=2)+'\n')
if __name__=='__main__':main()
