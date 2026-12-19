"""Controlled exchanges in the five near-position legacy conflict pairs only.

All factors are set at initialization. Every intervention keeps the recipient's
camera, random draws, two other objects and probe design. No sensor is added.
"""
from pathlib import Path
import sys,csv,json,inspect,tempfile,argparse,os,concurrent.futures
import numpy as np
from memory import digest

FACTORS=('dy','dx','yaw','mass','mu')

def targets():
    p=[(int(r['left']),int(r['right']),int(r['slot'])) for r in
       csv.DictReader(open('development/position_pairs.csv'))
       if r['split']=='legacy' and r['disjoint']=='1']
    assert p==[(2,67,1),(2,79,1),(5,24,2),(19,80,2),(67,76,1)]
    return p

def setup(m,q,seed,i,target,values):
    rng=np.random.default_rng([seed,i,39431])
    d=mj.MjData(m);d.qpos[:9]=[*q,.04,-.04];d.ctrl[7:]=[.04,-.04]
    ids=[m.body('mug'+str(k)).id for k in range(3)]
    # Physical material parameters remain identical from first historical attempt to last recovery.
    for j in range(m.ngeom):
        name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,j) or ''
        if 'finger' in name and (m.geom_contype[j] or m.geom_conaffinity[j]):
            m.geom_friction[j,0]=.035
    phys=[]
    for k,bid in enumerate(ids):
        mode=int(rng.integers(5))
        if mode==0:dx,dy=rng.uniform(-.006,.006),rng.choice([-1,1])*.020+rng.uniform(-.005,.005)
        elif mode==1:dx,dy=rng.uniform(-.006,.006),rng.choice([-1,1])*.033+rng.uniform(-.006,.006)
        elif mode==2:dx,dy=rng.uniform(-.005,.005),rng.uniform(-.010,.010)
        elif mode==3:dx,dy=rng.uniform(-.007,.007),rng.uniform(-.040,.040)
        else:dx,dy=rng.uniform(-.006,.006),rng.uniform(-.030,.030)
        mass=float(rng.uniform(.13,.24))
        mu=float(rng.uniform(.055,.15) if mode in (2,3) else rng.uniform(.13,.50))
        yaw=np.pi/2+rng.uniform(-.12,.12)
        if k==target:
            dy,dx,yaw,mass,mu=values
        c,s=np.cos(yaw),np.sin(yaw)
        center=np.array([X0+dx,XS[str(k)]+dy])-SCALE*(np.array([[c,-s],[s,c]])@[.015,-.0016])
        d.joint('cup'+str(k)).qpos[:]=[*center,.002,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        # Body inertia scaled from the captured base inertia, independent across worlds.
        m.body_mass[bid]=mass
        m.body_inertia[bid]=BASE_INERTIA[k]*mass/BASE_MASS[k]
        for j in np.flatnonzero(m.geom_bodyid==bid):
            m.geom_friction[j,0]=mu
            if m.geom_group[j]==1:m.geom_rgba[j,:3]=COLORS[k]
        phys.append(dict(mode=mode,dx=float(dx),dy=float(dy),mass=mass,mu=mu,yaw=float(yaw)))
    m.vis.headlight.ambient[:]=rng.uniform(.33,.47);m.vis.headlight.diffuse[:]=rng.uniform(.35,.47)
    qpos=d.qpos.copy()
    mj.mj_setConst(m,d);d.qpos[:]=qpos;d.qvel[:]=0;d.ctrl[7:]=[.04,-.04];mj.mj_forward(m,d);d.ctrl[:7]=d.qfrc_bias[:7];mj.mj_step(m,d,nstep=300)
    assert not d.warning.number.any()
    # Fixed, informative exploration actions; order randomized independently.
    plan=[]
    for k in rng.permutation(3):
        # Four attempts: nominal, a randomly chosen offset, matched tighter offset and slow grip.
        off=int(rng.integers(1,5))
        seq=[0,off,off+5,off+10]
        for a in rng.permutation(seq):plan.append((int(k),int(a)))
    return snap(m,d),phys,plan

def check_source(p):
    active=inspect.getsource(setup).rstrip().replace('def setup(m,q,seed,i,target,values):','def setup_scene(m,q,seed,i):')
    active=active[:active.index('        if k==target:')]+active[active.index('        c,s=np.cos(yaw)'):]
    assert inspect.getsource(p.setup_scene).rstrip()==active

def job(w,n,previous,tmp):
    import physics as P
    from material_twins import measure
    global BASE_INERTIA,BASE_MASS,mj,XS,X0,SCALE,COLORS,snap
    mj,XS,X0,SCALE,COLORS,snap=P.mj,P.XS,P.X0,P.SCALE,P.COLORS,P.snap
    check_source(P)
    old=Path(previous)
    raw=Path(tmp)
    m,assets=P.build();q=P.homepose(m);idx=P.setup(m)
    BASE_MASS=m.body_mass[idx[0]].copy()
    BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id
    m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    with np.load('references.npz') as arrays:
        refs={(k,a):arrays[f'{k}_{a}_0'] for k in range(3) for a in range(15)}
    cam=mj.Renderer(m,height=192,width=320)
    try:
        for p,(left,right,k) in enumerate(targets()):
            orig=[json.loads((old/'confirm/private'/f'{b:04}.json').read_text()) for b in [left,right]]
            for side,base in enumerate(orig):
                i=base['i']
                assert base['assets']==assets and base['seed']==62190819
                for mask in range(32):
                    ix=p*64+side*32+mask
                    if ix%n!=w:continue
                    path=raw/f'{ix:04}.json'
                    if path.exists():
                        assert digest(path.with_suffix('.bin').read_bytes())==json.loads(path.read_text())['sha']
                        continue
                    vals=[orig[(mask>>j)&1]['phys'][k][f] for j,f in enumerate(FACTORS)]
                    s,parameters,plan=setup(m,q,62190819,i,k,vals)
                    assert plan==[(e['k'],e['a']) for e in base['past']]
                    assert all(parameters[t]==base['phys'][t] for t in range(3) if t!=k)
                    assert [parameters[k][f] for f in FACTORS]==vals
                    restored=(mask==side*31)
                    if restored:assert digest(s.tobytes())==base['checkpoint'] and parameters==base['phys']
                    with tempfile.TemporaryDirectory(dir=raw) as tmpdir:
                        b,pub=measure(m,idx,cam,refs,s,plan,Path(tmpdir))
                    if restored:assert b==(old/'archives/shared_uniform'/f'{i:04}.bin').read_bytes()
                    path.with_suffix('.bin').write_bytes(b)
                    ys=[];traces=[];met=[]
                    for a in range(15):
                        tr,end,_,_=P.run(m,idx,s,refs[k,a],k)
                        r=P.metrics(tr)[k]
                        trace=[digest(tr.tobytes()),digest(end.tobytes())]
                        if restored:
                            u=base['details'][15*k+a]
                            assert trace==[u['trace'],u['end']] and r['success']==u['success']
                        ys.append(int(r['success']))
                        traces.append(trace)
                        met.append([float(r[z]) for z in ['lift','tilt','force','max_force']])
                    rec=dict(ix=ix,pair=p,side=side,mask=mask,scene=i,slot=k,parameters=vals,
                        checkpoint=digest(s.tobytes()),sha=digest(b),pub=pub,labels=ys,hashes=traces,metrics=met)
                    f=path.with_suffix('.part')
                    f.write_text(json.dumps(rec,sort_keys=True));os.replace(f,path)
                    print(ix,'verified' if restored else 'done',flush=True)
    finally:
        if hasattr(cam,'close'):cam.close()

if __name__=='__main__':
    config=argparse.ArgumentParser()
    config.add_argument('--workers',type=int,default=12)
    config.add_argument('--previous',default='old')
    config.add_argument('--tmp',default='crossover/raw')
    args=config.parse_args()
    Path(args.tmp).mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=[pool.submit(job,w,args.workers,args.previous,args.tmp) for w in range(args.workers)]
        for r in results:r.result()
    assert len(list(Path(args.tmp).glob('*.json')))==320
