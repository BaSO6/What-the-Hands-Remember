"""Panda blind recall benchmark. Run --pilot to test synthetic controls without opening the data."""
import argparse, hashlib, importlib.util, json, os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from score import score,sha,HERE,audit

HOME=np.array([0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4])
DT=.002
MOVE,HOLD,TAIL=2500,250,50
N=MOVE+HOLD
# 10s^3 - 15s^4 + 6s^5, then zero speed and acceleration hold.
s=np.minimum(np.arange(N)/MOVE,1.)
u=10*s**3-15*s**4+6*s**5
du=30*s**2*(1-s)**2/(MOVE*DT)
ddu=60*s*(1-s)*(1-2*s)/(MOVE*DT)**2
def model():
    path=Path(importlib.util.find_spec('robosuite').origin).parent/'models/assets/robots/panda/robot.xml'
    root=ET.parse(path).getroot()
    sig={'robot.xml':sha(path)}
    xml_assets={}
    for g in root.findall('asset/mesh'):
        f=path.parent/g.get('file')
        sig[g.get('file')]=sha(f)
        g.set('file',f.name)
        xml_assets[f.name]=f.read_bytes()
    ET.SubElement(root,'compiler',angle='radian')
    ET.SubElement(root,'option',timestep=str(DT),integrator='implicitfast',iterations='60',tolerance='1e-10')
    xml=ET.tostring(root,encoding='unicode')
    sig['assembled.xml']=hashlib.sha256(xml.encode()).hexdigest()
    m=mj.MjModel.from_xml_string(xml,assets=xml_assets)
    assert m.nq==m.nv==m.nu==m.njnt==7
    assert all(m.jnt_limited) and all(m.actuator_ctrllimited)
    assert np.all(m.actuator_trnid[:,0]==np.arange(7)) and np.all(m.actuator_gear[:,0]==1)
    return m,sig
def stamp(m,sig):
    return dict(sha256={x:sha(HERE/x) for x in ['return_arm.py','score.py']},assets=sig,
        timestep=DT,home=HOME.tolist(),limits=m.jnt_range.tolist(),ctrl_limits=m.actuator_ctrlrange.tolist(),
        mujoco=mj.__version__,moving_steps=MOVE,holding_steps=HOLD,tail_intervals=TAIL,
        thresholds=dict(position_m=.03,geodesic_deg=15,joint_rms_rad=.10))
def goal(m,q):
    # Separate scoring-only FK. No reference to the servo simulation state.
    target=mj.MjData(m)
    target.qpos[:]=q
    mj.mj_kinematics(m,target)
    body=m.body('right_hand').id
    return target.xpos[body].copy(),target.xmat[body].reshape(3,3).copy()
def rollout(m,stored):
    lo,hi=m.jnt_range.T
    cl,ch=m.actuator_ctrlrange.T
    cmd=np.minimum(np.maximum(stored,lo+.005),hi-.005)
    delta=cmd-HOME
    qs=HOME+u[:,None]*delta
    vs=du[:,None]*delta
    acc=ddu[:,None]*delta
    d=mj.MjData(m)
    d.qpos[:]=HOME
    mj.mj_forward(m,d)
    sid=m.body('right_hand').id
    qp=np.empty((N+1,7));vel=np.empty_like(qp);tau=np.empty((N,7))
    sat=np.zeros(N,bool);nc=np.zeros(N,np.int32)
    xyz=np.empty((TAIL+1,3));rot=np.empty((TAIL+1,3,3))
    mass=np.empty((7,7))
    qp[0]=d.qpos;vel[0]=d.qvel
    for t in range(N):
        mj.mj_step1(m,d)
        mj.mj_fullM(m,mass,d.qM)
        # Computed torque, model bias plus passive-force compensation.
        request=d.qfrc_bias-d.qfrc_passive+mass@(acc[t]+400*(qs[t]-d.qpos)+40*(vs[t]-d.qvel))
        tau[t]=np.minimum(np.maximum(request,cl),ch)
        sat[t]=not np.array_equal(tau[t],request)
        nc[t]=d.ncon
        d.ctrl[:]=tau[t]
        mj.mj_step2(m,d)
        qp[t+1]=d.qpos;vel[t+1]=d.qvel
        if t+1>=N-TAIL:
            mj.mj_kinematics(m,d)
            xyz[t+1-N+TAIL]=d.xpos[sid]
            rot[t+1-N+TAIL]=d.xmat[sid].reshape(3,3)
    tol=np.maximum(np.maximum(qp-hi,lo-qp),0.)
    exceeds=np.maximum(np.maximum(stored-hi,lo-stored),0.)
    assert abs(d.time-N*DT)<1e-9 and np.isfinite(qp).all() and np.isfinite(tau).all()
    return dict(q=qp[-TAIL-1:].copy(),xyz=xyz,rotation=rot,command_q=cmd,
        valid=bool(not tol.any() and not d.warning.number.any()),
        input_excess=exceeds,execution_excess=tol.max(0),warning_counts=d.warning.number.copy(),
        saturation_steps=int(sat.sum()),contact_steps=int((nc>0).sum()),
        peak_abs_velocity=np.max(abs(vel),0),peak_abs_torque=np.max(abs(tau),0)),(qp,vel,tau)
def inputs():
    path=HERE.parent/'droid'
    rows=[json.loads(l) for l in (path/'index.jsonl').read_text().splitlines() if l.strip()]
    rows=sorted(rows,key=lambda r:int(r['id']))
    assert [int(r['id']) for r in rows]==list(range(100))
    q=[];length=[];frames=[];fingerprints=[]
    for i,r in enumerate(rows):
        f=path/'episodes'/('%03d'%i)/'signals.npz'
        n=int(r['frames']);t=(n-1)*4//5
        with np.load(f,allow_pickle=False) as src:
            joints=src['joint_position']
            assert n>0 and joints.shape==(n,7) and np.isfinite(joints[t]).all()
            q.append(joints[t].astype(np.float32))
        length.append(n);frames.append(t)
        fingerprints.append(hashlib.sha256(q[-1].tobytes()).hexdigest())
    return np.array(q),np.array(length),np.array(frames),fingerprints
def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    for opt in ['pilot','lock','run','verify']:group.add_argument('--'+opt,action='store_true')
    arg=parser.parse_args()
    m,sig=model()
    meta=stamp(m,sig)
    lock=HERE/'method.lock'
    if arg.lock:
        with lock.open('x') as f:json.dump(meta,f,sort_keys=True,indent=2)
        print(sha(lock));return
    if arg.pilot:
        rng=np.random.default_rng(69422)
        lo,hi=m.jnt_range.T
        Q=np.vstack([HOME,rng.uniform(lo+.1,hi-.1,(8,7)),[0.,-.4,.1,-2.5,-.1,2.2,.6]]).astype(np.float32)
        length=np.full(len(Q),11);frames=np.full(len(Q),8)
    else:
        assert meta==json.loads(lock.read_text())
        Q,length,frames,signatures=inputs()
        if arg.run:assert not any((HERE/path).exists() for path in ('endpoint.npy','tail.npz','worst.npz','trajectory.npz','audit.json'))
    rows=[];tracks=[]
    for i,q in enumerate(Q):
        row,track=rollout(m,q.astype(float))
        rows.append(row);tracks.append(track)
        if i%20==19:print('finished',i+1,flush=True)
    data={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    x,r=map(np.stack,zip(*(goal(m,q) for q in Q)))
    data.update(id=np.arange(len(Q)),target_q=Q,target_xyz=x,target_rotation=r,
        length=length,frame=frames,time=np.arange(N-TAIL,N+1)*DT)
    ok,err=score(data)
    tr=dict(zip(['q','qvel','tau'],map(np.stack,zip(*tracks))))
    print('diagonal',ok.trace(),'different-target successes',ok.sum()-ok.trace(),'invalid',np.flatnonzero(~data['valid']))
    print('max diagonal errors',{k:float(np.diagonal(v).max()) for k,v in err.items()})
    if arg.pilot:
        print('saturation',data['saturation_steps'],'contacts',data['contact_steps'],'velocity',data['peak_abs_velocity'].max(0));return
    if arg.verify:
        audit()
        for name,d in [('tail.npz',data),('worst.npz',err),('trajectory.npz',tr)]:
            with np.load(HERE/name) as r:
                assert set(r.files)==set(d)
                for k,v in d.items():np.testing.assert_allclose(r[k],v,rtol=1e-11,atol=1e-11)
        assert signatures==json.loads((HERE/'audit.json').read_text())['target_f32_sha256']
        print('Full simulation replay passed');return
    np.savez(HERE/'tail.npz',**data)
    np.savez(HERE/'worst.npz',**err)
    np.save(HERE/'endpoint.npy',ok)
    np.savez(HERE/'trajectory.npz',**tr)
    summary=dict(target_f32_sha256=signatures,sha256={p:sha(HERE/p) for p in ['tail.npz','worst.npz','trajectory.npz','endpoint.npy','method.lock','score.py','return_arm.py']},
        raw_limit_excess_ids=np.flatnonzero(data['input_excess'].max(1)>0).tolist(),
        clipped_ids=np.flatnonzero((data['command_q']!=Q).any(1)).tolist(),
        invalid_ids=np.flatnonzero(~data['valid']).tolist(),contact_ids=np.flatnonzero(data['contact_steps']).tolist(),
        saturated_ids=np.flatnonzero(data['saturation_steps']).tolist(),failed_diagonal_ids=np.flatnonzero(~np.diag(ok)).tolist(),
        off_diagonal_pairs=np.argwhere(ok&~np.eye(len(Q),dtype=bool)).tolist())
    (HERE/'audit.json').write_text(json.dumps(summary,indent=2))
    audit()
if __name__=='__main__':main()
