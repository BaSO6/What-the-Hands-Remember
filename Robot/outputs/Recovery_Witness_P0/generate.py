"""MuJoCo P0, fresh history and enumerated physical correction. Public side never contains hidden modes."""
from tri import *
from collections import defaultdict
from io import BytesIO
from copy import deepcopy

TIMES=(0,740,1140,1440,1810,2479)
ACTIONS=[(x,tight) for tight in (0,1) for x in (-1,0,1)]

def prior_recipe(m,q,lateral):
    t=np.arange(0,N+1,20)*DT
    def ramp(a,b):
        x=np.clip((t-a)/b,0,1)
        return 10*x**3-15*x**4+6*x**5
    s=ramp(0,.53)-ramp(1.85,.56)
    pos=np.c_[.38+(X0-.38)*s,lateral*s,.30-.095*s-.152*(ramp(.55,.58)-ramp(1.49,.35))]
    joints=ik(m,q,pos)
    aperture=.04-.023*(ramp(1.15,.26)-ramp(1.84,.24))
    ts=np.arange(N)*DT
    sp=CubicSpline(t,joints,axis=0)
    return np.column_stack((sp(ts),sp(ts,1),sp(ts,2),np.interp(ts,t,aperture)))

def run_sim(m,indices,s,ref,k,weak=0,tight=0,camera=None):
    # Own-robot proprioception and camera only leave this function as public data.
    rr=ref.copy()
    rr[:,-1]=np.clip(rr[:,-1]+(weak*.019-tight*.019)*(0.04-rr[:,-1])/.023,.007,.04)
    d=restore(m,s);mj.mj_forward(m,d)
    ids,lookup,sid=indices
    f=np.empty(6);mass=np.empty((m.nv,m.nv));tr=np.empty((N,25));frames=[]
    offset=np.array([.015,-.0016,.058])*SCALE
    for t,r in enumerate(rr):
        mj.mj_fullM(m,mass,d.qM)
        ddq=5400*(r[:7]-d.qpos[:7])+145*(r[7:14]-d.qvel[:7])+r[14:21]
        d.ctrl[:7]=mass[:7,:7]@ddq+d.qfrc_bias[:7];d.ctrl[7:]=[r[-1],-r[-1]]
        if camera is not None and t in TIMES:
            camera.update_scene(d,camera='front')
            frame=Image.fromarray(camera.render().copy())
            b=BytesIO();frame.save(b,format='JPEG',quality=88,subsampling=0)
            frames.append(b.getvalue())
        mj.mj_step(m,d)
        tr[t,:9]=d.xpos[ids].ravel();tr[t,9:12]=d.xmat[ids,8];tr[t,12:18]=0
        ix=lookup[d.contact.geom1,d.contact.geom2]
        for ci in np.flatnonzero(ix>=0):
            mj.mj_contactForce(m,d,int(ci),f);tr[t,12+ix[ci]]+=f[0]
        tr[t,18:21]=d.site_xpos[sid];tr[t,21]=d.qpos[7]-d.qpos[8]
        tr[t,22:25]=d.xpos[ids[k]]+d.xmat[ids[k]].reshape(3,3)@offset
    if d.warning.number.any() or not np.isfinite(tr).all():
        raise RuntimeError('bad physics')
    return tr,snap(m,d),frames

def scene(m,q,seed,i):
    rng=np.random.default_rng([seed,i,49381])
    s,plan,dirs=start(m,q,seed,i)
    family=i%5
    sign=2*np.array(dirs)-1
    d=restore(m,s)
    if family!=0:
        for k in range(3):
            d.joint('cup'+str(k)).qpos[1]-=MAG*sign[k]
        d.qvel[:]=0
        mj.mj_forward(m,d);mj.mj_step(m,d,nstep=300)
    # Keep camera geometry fixed; same distribution of lighting in every family.
    m.vis.headlight.ambient[:]=rng.uniform(.31,.49)
    m.vis.headlight.diffuse[:]=rng.uniform(.32,.50)
    biases=sign if family in (1,3,4) else np.zeros(3,int)
    weakness=int(family in (2,3))
    future=biases.copy()
    if family==4:future*=int(rng.choice([0,-1]))
    return snap(m,d),[k for k,h in plan],biases,weakness,future,sign

def generate(split,worker,workers,n,seed):
    root=Path(split);pub=root/'public';priv=root/'private'
    pub.mkdir(parents=True,exist_ok=True);priv.mkdir(parents=True,exist_ok=True)
    m,hashes=build();q=homepose(m);indices=setup(m)
    cid=m.camera('front').id;m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    camera=mj.Renderer(m,height=192,width=320)
    history_refs={(k,j):prior_recipe(m,q,XS[str(k)]+MAG*j) for k in range(3) for j in (-1,0,1)}
    recovery_refs={(k,j):recipe(m,q,XS[str(k)]+MAG*j) for k in range(3) for j in (-2,-1,0,1,2)}
    for i in range(worker,n,workers):
        p=pub/f'{i:04}';p.mkdir(exist_ok=True)
        s,order,bias,weak,future,sign=scene(m,q,seed,i)
        rec={};hist=[]
        for k in order:
            tr,s,images=run_sim(m,indices,s,history_refs[k,int(bias[k])],k,weak=weak,camera=camera)
            assert len(images)==len(TIMES)
            for t,jpg in zip(TIMES,images):
                (p/f'{k}_{t}.jpg').write_bytes(jpg)
            own=tr[np.array(TIMES),18:22].round(5).tolist()
            rec[str(k)]=dict(t=TIMES,robot=own)
            peak=float((tr[:,3*k+2]-tr[0,3*k+2]).max())
            hist.append(dict(k=k,peak_lift_mm=round(peak*1000,3),max_target_contact=float(tr[:,12+2*k:14+2*k].max())))
        (p/'rec.json').write_text(json.dumps(dict(order=order,records=rec),sort_keys=True))
        pid=sh(s.tobytes())
        # Save historical checkpoint for exact scoring replay and branch provenance.
        np.save(priv/f'{i:04}.npy',s)
        yy=[];detail=[]
        for k in range(3):
            qy=[]
            for a,(correction,tight) in enumerate(ACTIONS):
                tr,end,_=run_sim(m,indices,s,recovery_refs[k,int(future[k])+correction],k,weak=weak,tight=tight)
                met=metrics(tr)[k]
                qy.append(met['success'])
                detail.append(dict(k=k,a=a,**{q:float(v) for q,v in met.items()},trace=sh(tr.tobytes()),end=sh(end.tobytes())))
            yy.append(qy)
        obj=dict(i=i,family=i%5,seed=seed,bias=bias.tolist(),future=future.tolist(),weak=weak,sign=sign.tolist(),hist=hist,checkpoint=pid,outcomes=yy,details=detail,assets=hashes)
        (priv/f'{i:04}.json').write_text(json.dumps(obj))
        print(split,i,'done',flush=True)
    camera.close()

if __name__=='__main__':
    generate(sys.argv[1],*map(int,sys.argv[2:]))
