"""Contact-rich persistent physical recovery worlds; public RGB and robot telemetry only."""
from tri import *
from io import BytesIO

# Slots are arranged from camera left to right. Fixed visible object colors identify them.
COLORS=np.array([[.77,.13,.12],[.13,.64,.17],[.12,.27,.80]])
POS=[(0.,0.),(0.,-.04),(0.,-.02),(0.,.02),(0.,.04)]
# Position perturbation, aperture and lift duration.
ACT=[(x,y,g,s) for g,s in [(0.024,.45),(.017,.45),(.013,.95)] for x,y in POS]
HIST_ACTIONS=(2,7,12)
N2=3240
TS=(0,800,1200,1450,1570,1750,1950,2180,2400,3239)
CAP=4096

def ref(m,q,k,a,history):
    dx,dy,grip,duration=ACT[a]
    t=np.arange(0,N2+1,20)*DT
    def ramp(u,v):
        w=np.clip((t-u)/v,0,1)
        return 10*w**3-15*w**4+6*w**5
    s=ramp(0,.55)
    if history:s-=ramp(3.26,.75)
    # The lift stays closed for 300ms before controlled lowering and release.
    lift=ramp(1.48,duration)
    if history:lift-=ramp(2.53,.43)
    reach=ramp(.55,.55)
    if history:reach-=ramp(3.26,.75)
    pos=np.c_[.38+(X0+dx-.38)*s,(XS[str(k)]+dy)*s,.30-.095*s-.152*reach+.117*lift]
    joints=ik(m,q,pos)
    close=ramp(1.12,.30)
    if history:close-=ramp(2.99,.22)
    aperture=.04-(.04-grip)*close
    ts=np.arange(N2)*DT
    spl=CubicSpline(t,joints,axis=0)
    return np.column_stack((spl(ts),spl(ts,1),spl(ts,2),np.interp(ts,t,aperture)))

def setup_scene(m,q,seed,i):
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

def track(im,k):
    # RGB only: one dominant primary-color channel identifies the known object.
    v=np.asarray(im,dtype=np.float32)
    ch=(0,1,2)[k];oth=np.max(np.delete(v,ch,axis=2),2)
    mask=(v[:,:,ch]>45)&(v[:,:,ch]>oth*1.20+12)
    ys,xs=np.where(mask)
    if len(xs)<5:return [-1.,-1.,0.]
    return [float(xs.mean()/im.width),float(ys.mean()/im.height),float(len(xs)/(im.width*im.height))]

def run(m,idx,state,r,k,camera=None):
    d=restore(m,state);mj.mj_forward(m,d)
    ids,lookup,sid=idx
    f=np.empty(6);mass=np.empty((m.nv,m.nv));tr=np.empty((N2,25))
    samples=[];frames=[]
    offs=np.array([.015,-.0016,.058])*SCALE
    for t,p in enumerate(r):
        mj.mj_fullM(m,mass,d.qM)
        ddq=5400*(p[:7]-d.qpos[:7])+145*(p[7:14]-d.qvel[:7])+p[14:21]
        d.ctrl[:7]=mass[:7,:7]@ddq+d.qfrc_bias[:7];d.ctrl[7:]=[p[-1],-p[-1]]
        mj.mj_step(m,d)
        tr[t,:9]=d.xpos[ids].ravel();tr[t,9:12]=d.xmat[ids,8];tr[t,12:18]=0
        hits=lookup[d.contact.geom1,d.contact.geom2]
        for j in np.flatnonzero(hits>=0):
            mj.mj_contactForce(m,d,int(j),f);tr[t,12+hits[j]]+=f[0]
        tr[t,18:21]=d.site_xpos[sid];tr[t,21]=d.qpos[7]-d.qpos[8]
        tr[t,22:25]=d.xpos[ids[k]]+d.xmat[ids[k]].reshape(3,3)@offs
        if camera is not None and t in TS:
            camera.update_scene(d,camera='front')
            im=Image.fromarray(camera.render().copy())
            # Sensor channels: historical gripper pose, aperture, bilateral tactile force, motor force, RGB-tracked target center.
            values=np.r_[tr[t,18:22],tr[t,12+2*k:14+2*k],d.actuator_force[7:9],track(im,k)]
            samples.append(np.round(values,5).tolist())
            if t in (1450,2400,3239):frames.append(im.resize((160,96),Image.Resampling.BOX))
    if d.warning.number.any() or not np.isfinite(tr).all():raise RuntimeError('bad physics')
    return tr,snap(m,d),samples,frames

def packet(frames):
    im=Image.new('RGB',(480,96))
    for j,p in enumerate(frames):im.paste(p,(160*j,0))
    for quality in range(90,4,-5):
        b=BytesIO();im.save(b,format='JPEG',quality=quality)
        v=b.getvalue()
        if len(v)<=CAP:return v
    raise ValueError('JPEG budget')

def simulate(split,w,nw,n,seed):
    root=Path(split);pub=root/'public';priv=root/'private'
    pub.mkdir(parents=True,exist_ok=True);priv.mkdir(parents=True,exist_ok=True)
    m,hashes=build();q=homepose(m);idx=setup(m)
    global BASE_MASS,BASE_INERTIA
    BASE_MASS=m.body_mass[idx[0]].copy();BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id;m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    cam=mj.Renderer(m,height=192,width=320)
    ref_file=Path('references.npz')
    if ref_file.exists():
        with np.load(ref_file) as arrays: refs={(k,a,False):arrays[f'{k}_{a}_0'] for k in range(3) for a in range(len(ACT))}
    else: refs={(k,a,h):ref(m,q,k,a,h) for k in range(3)for a in range(len(ACT)) for h in (False,)}
    for i in range(w,n,nw):
        p=pub/f'{i:04}';p.mkdir(exist_ok=True)
        s,phys,plan=setup_scene(m,q,seed,i)
        fixture=s.copy()
        rec=[[]for k in range(3)];past=[]
        for k,a in plan:
            tr,attempt_end,obs,frames=run(m,idx,fixture,refs[k,a,False],k,cam)
            s=fixture.copy()
            assert len(frames)==3 and len(obs)==len(TS)
            e=len(rec[k]);(p/f'{k}_{e}.jpg').write_bytes(packet(frames))
            rec[k].append(dict(action=a,samples=obs))
            z=tr[:,3*k+2]-tr[0,3*k+2]
            # Qualify physical loss before active gripper release, not ordinary lowering.
            peak=float(z[1480:2440].max());min_after=float(z[-300:].min())
            f=tr[:,12+2*k:14+2*k]
            past.append(dict(k=k,a=a,peak_mm=peak*1000,hold_mm=min_after*1000,slip=int(peak>=.018 and peak-min_after>=.012 and f[1480:2440].min(axis=1).max()>.2),max_force=float(f.max())))
        (p/'rec.json').write_text(json.dumps(rec))
        pid=sh(s.tobytes());np.save(priv/f'{i:04}.npy',s)
        result=[];details=[]
        for k in range(3):
            ys=[]
            for a in range(len(ACT)):
                tr,end,_,_=run(m,idx,s,refs[k,a,False],k)
                met=metrics(tr)[k]
                ys.append(met['success'])
                details.append(dict(k=k,a=a,**{z:float(v)for z,v in met.items()},trace=sh(tr.tobytes()),end=sh(end.tobytes())))
            result.append(ys)
        (priv/f'{i:04}.json').write_text(json.dumps(dict(i=i,seed=seed,phys=phys,past=past,outcomes=result,details=details,checkpoint=pid,assets=hashes)))
        print(split,i,'done',flush=True)
    if hasattr(cam,"close"):cam.close()

if __name__=='__main__':simulate(sys.argv[1],*map(int,sys.argv[2:]))
