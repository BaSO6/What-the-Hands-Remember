"""Secondary causal diagnostic. Run ONLY on 31 earlier cases, independent of blind cohorts.
The initialization below duplicates physics.setup_scene with a single change:
override mass/friction before settling, keeping all RNG draws and other bodies.
"""
from physics import *
from memory import seal,unpack,digest
from pathlib import Path
import tempfile, inspect, csv, json, sys, hashlib

def setup_material(m,q,seed,i,target,material):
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
        if target==k and material is not None:
            mass,mu=material
            assert .13<mass<.24
            assert (.055<mu<.15 if mode in (2,3) else .13<mu<.50)
        yaw=np.pi/2+rng.uniform(-.12,.12)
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

def assert_generator():
    reference=inspect.getsource(setup_scene).rstrip()
    active=inspect.getsource(setup_material).rstrip()
    active=active.replace('def setup_material(m,q,seed,i,target,material):','def setup_scene(m,q,seed,i):')
    active=active[:active.index('        if target==k')]+active[active.index('        yaw=np.pi/2'):]
    assert reference==active

def settings(physics):
    yield 'original',None
    low,high=(.055,.15) if physics['mode'] in (2,3) else (.13,.50)
    for im,mass in enumerate([.140,.185,.230]):
        for jf,q in enumerate([.1,.5,.9]):
            yield f'm{im}f{jf}',(mass,round(low+q*(high-low),7))

def measure(m,idx,cam,refs,s,plan,fp):
    hist=[[] for _ in range(3)]
    for k,a in plan:
        tr,end,obs,frames=run(m,idx,s,refs[k,a],k,cam)
        assert len(frames)==3 and len(obs)==10
        j=len(hist[k])
        hist[k].append(dict(action=a,samples=obs))
        (fp/f'{k}_{j}.jpg').write_bytes(packet(frames))
    (fp/'rec.json').write_text(json.dumps(hist))
    b=seal(fp)
    rows=list(unpack(b))
    assert len(b)==27254
    return b,digest(b''.join(p.read_bytes() for p in sorted(fp.iterdir())))

def work(worker,nw,previous,only=-1):
    assert_generator()
    root=Path('twins/raw')
    root.mkdir(parents=True,exist_ok=True)
    cases=list(csv.DictReader(open('audit/missed31.csv')))
    assert len(cases)==31
    m,hashes=build();q=homepose(m);idx=setup(m)
    global BASE_MASS,BASE_INERTIA
    BASE_MASS=m.body_mass[idx[0]].copy()
    BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id
    m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    cam=mj.Renderer(m,height=192,width=320)
    with np.load('references.npz') as arrays:
        refs={(k,a):arrays[f'{k}_{a}_0'] for k in range(3) for a in range(15)}
    try:
        for number,c in enumerate(cases):
            if only>=0 and number!=only:continue
            i=int(c['scene']);t=int(c['slot'])
            old=Path(previous)
            rec=json.loads((old/'confirm/private'/f'{i:04}.json').read_text())
            assert rec['seed']==62190819 and hashes==rec['assets']
            for j,(label,material) in enumerate(settings(rec['phys'][t])):
                if (number*10+j)%nw!=worker:continue
                slug=f'{i:04}_{t}_{label}'
                target=root/(slug+'.json')
                if target.exists():
                    check=json.loads(target.read_text())
                    assert check['sha']==digest((root/(slug+'.bin')).read_bytes())
                    continue
                s,phys,plan=setup_material(m,q,62190819,i,t,material)
                # Only the selected cup material may differ, from before the first probe.
                assert plan==[(r['k'],r['a']) for r in rec['past']]
                for k in range(3):
                    for key,val in rec['phys'][k].items():
                        if k!=t or key not in ('mass','mu') or material is None:
                            assert phys[k][key]==val
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    b,public_sha=measure(m,idx,cam,refs,s,plan,Path(temp))
                (root/(slug+'.bin')).write_bytes(b)
                if material is None:
                    assert b==(old/'archives/shared_uniform'/f'{i:04}.bin').read_bytes()
                    assert digest(s.tobytes())==rec['checkpoint']
                outcomes=[];evidence=[]
                for a in range(15):
                    tr,end,_,_=run(m,idx,s,refs[t,a],t)
                    metric=metrics(tr)[t]
                    outcomes.append(int(metric['success']))
                    trace=sh(tr.tobytes())
                    if material is None:
                        assert trace==rec['details'][t*15+a]['trace']
                    evidence.append(dict(a=a,trace=trace,end=sh(end.tobytes()),
                        **{k:float(v) for k,v in metric.items()}))
                if material is None:assert outcomes==rec['outcomes'][t]
                record=dict(scene=i,slot=t,world=label,mass=phys[t]['mass'],mu=phys[t]['mu'],
                        actions=[a for k,a in plan if k==t],sha=digest(b),public_sha=public_sha,outcomes=outcomes,
                        checkpoint=digest(s.tobytes()),branches=evidence)
                tmp=target.with_suffix('.tmp')
                tmp.write_text(json.dumps(record,sort_keys=True))
                tmp.replace(target)
                print(slug,'complete',flush=True)
    finally:
        if hasattr(cam,'close'):cam.close()

if __name__=='__main__':
    work(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
