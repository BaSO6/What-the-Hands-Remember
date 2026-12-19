"""Independent offline branch bank. No action label or outcome is exported before unsealing."""
from tri import *
from importlib.metadata import version
BASE_Y=np.asarray(list(XS.values()))
SEED=202612209
def centers(d):
    local=np.array([.015,-.0016,.058])*SCALE
    return np.stack([d.body('mug'+k).xpos+d.body('mug'+k).xmat.reshape(3,3)@local for k in XS])
def move(m,state,q,mask):
    d=restore(m,state);mj.mj_forward(m,d)
    before=centers(d);mass=np.empty((m.nv,m.nv))
    for k,y in XS.items():
        if mask>>int(k)&1:d.joint('cup'+k).qpos[1]+=2*(y-before[int(k),1])
    mj.mj_forward(m,d);mid=centers(d)
    assert np.max(abs((mid[:,1]-BASE_Y)-(before[:,1]-BASE_Y)*np.array([1-2*((mask>>k)&1)for k in range(3)])))<1e-10
    for _ in range(300):
        mj.mj_fullM(m,mass,d.qM)
        ddq=5400*(q-d.qpos[:7])-145*d.qvel[:7]
        d.ctrl[:7]=mass[:7,:7]@ddq+d.qfrc_bias[:7];d.ctrl[7:]=[.04,-.04]
        mj.mj_step(m,d)
    mj.mj_forward(m,d);after=centers(d)
    assert np.max(abs(d.qvel))<.01 and not d.warning.number.any() and np.max(abs(after-mid))<.00005
    return snap(m,d),np.stack([before,mid,after])
def write(p,x):
    p.with_suffix('.tmp').write_text(json.dumps(x,indent=1));p.with_suffix('.tmp').rename(p)
def seal(path,files):write(path,{str(f):sh(f.read_bytes())for f in sorted(files)})
def run(w):
    start_t=time.monotonic()
    p=Path('data')/('p%02d'%w)
    p.mkdir(parents=True)
    qdir=p/'private';qdir.mkdir(mode=0o700)
    m,assets=build();q=homepose(m);refs0=refs(m,q);idx=setup(m)
    np.savez_compressed(qdir/'refs.npz',**refs0)
    write(qdir/'meta.json',dict(versions={k:version(k) for k in ['numpy','mujoco','scipy','robosuite']},assets=assets,seed=SEED,worker=w,sources={k:sh(Path(k).read_bytes())for k in ('run.py','tri.py','cpu.sh')}))
    states={};public=[]
    for i in range(w,256,24):
        init,plan,dirs=start(m,q,SEED,i)
        s=init;hist=[];ha={};details=[]
        for k,h in plan:
            tr,u,s,_=simulate(m,idx,s,refs0[f'h{k}_{h}'],k)
            stats=metrics(tr)
            assert max(x['motion']for x in stats)<.05 and max(x['max_force']for x in stats)==0 and tr[:,21].min()<.04 and tr[-1,21]>.075
            hist.append(features(tr,k));ha[str(k)]=tr
            details.append(dict(k=k,h=h,control=sh(u.tobytes()),trace=sh(tr.tobytes()),end=sh(s.tobytes())))
        pid=sh(s.tobytes())
        public.append(dict(scene=i,physical_id=pid,history=hist))
        np.savez_compressed(qdir/f'h{i}.npz',init=init,state=s,**ha)
        write(qdir/f'h{i}.json',details)
        states[i]=s
        print('history',i,round(time.monotonic()-start_t,2),flush=True)
    write(p/'public.json',public)
    seal(p/'history.lock',[p/'public.json',*qdir.glob('*')])
    changed={};sensors=[]
    for i,s in states.items():
        cases=[move(m,s,q,mask)for mask in range(8)]
        starts=np.stack([x[0]for x in cases]);geom=np.stack([x[1]for x in cases])
        sensors.append((geom[:,2,:,1]-BASE_Y)*1000);changed[i]=starts
        np.savez_compressed(qdir/f'c{i}.npz',starts=starts,centers=geom)
        print('worlds',i,round(time.monotonic()-start_t,2),flush=True)
    np.save(p/'sensors.npy',np.stack(sensors))
    seal(p/'worlds.lock',[p/'history.lock',p/'sensors.npy',*qdir.glob('c*.npz')])
    for i,starts in changed.items():
        rows=[]
        for mask,s in enumerate(starts):
            arr={}
            for a in range(6):
                tr,u,end,_=simulate(m,idx,s,refs0[f'a{a}'],a//2)
                arr[str(a)]=tr
                rows.append(dict(scene=i,mask=mask,action=a,state=sh(s.tobytes()),control=sh(u.tobytes()),trace=sh(tr.tobytes()),end=sh(end.tobytes()),limits=int(np.any((u<m.actuator_ctrlrange[:,0])|(u>m.actuator_ctrlrange[:,1]),axis=1).sum())))
            np.savez_compressed(qdir/f'b{i}_{mask}.npz',**arr)
        write(qdir/f'actions{i}.json',rows)
        print('block',i,round(time.monotonic()-start_t,2),flush=True)
    seal(p/'branches.lock',[p/'worlds.lock',*qdir.glob('b*.npz'),*qdir.glob('actions*.json')])
    print('sealed',w,round(time.monotonic()-start_t,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
