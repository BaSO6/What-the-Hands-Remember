"""Fixed-clock DEV pilot. Counterfactual restoration uses only the executed prefix."""
import argparse, contextlib, hashlib, json, random, sys, time, traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
from deployment_audit_v3 import ROOT, OLD, V21, read, digest, atomic_json, save_once
from opportunity_runner_v2 import pose, sensor_timing
from replay_audit import Runtime,camera,contract
from factorial import prefix,fingerprint
from engine import write_gz
from v17_worker import native_success
from common import gpu_gate,osmesa_gate

AXES=dict(x=[1,0,0],y=[0,1,0],z=[0,0,1],xy=[1,1,0],yz=[0,1,1])
def public_menu(nominal,key,fraction):
    if key=='noop':return np.zeros(3),True
    direction=np.array(AXES[key[1:]],float);direction/=np.linalg.norm(direction)
    radius=max(0.,min(.1,1.-np.max(np.abs(nominal[:3]))))
    return (1 if key[0]=='+' else -1)*fraction*radius*direction,radius>1e-10
def eligible(t,study):return t in ((8,12,20) if study=='short' else (12,20))
def schedule(study,seed):
    axes=[sign+a for a in 'xyz' for sign in '+-']
    if study=='terminal':
        rows=[(k,.5,h,0) for h in (0,1,3,6) for k in axes]+[('noop',0,h,r) for h in (0,1,3,6) for r in (0,1)]
    else:
        edited=[(a,f,0,0) for a in axes for f in (.25,.5,1.)]+[(s+a,.5,0,0) for a in ('xy','yz') for s in '+-']
        ix=np.random.default_rng(seed).choice(len(edited),2,replace=False)
        rows=edited+[(*edited[i][:3],1) for i in ix]+[('noop',0,0,r) for r in (0,1,2)]
    rng=np.random.default_rng(seed+100);return [rows[i] for i in rng.permutation(len(rows))]
def native(x):
    if isinstance(x,dict):return {k:native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x
def checksum(obj):
    return hashlib.sha256(json.dumps(native(obj),sort_keys=True,allow_nan=False).encode()).hexdigest()
def rngs(rt):
    torch=rt.v.torch
    return dict(py=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state().tolist(),
                torch_cuda=torch.cuda.get_rng_state().tolist())
def sensors(rt):
    env=rt.v.env.env
    return {k:dict(value_sha=checksum(np.asarray(v.obs)) if v.obs is not None else None,
                   clock={n:getattr(v,n) for n in ('_time_since_last_sample','_sampling_timestep','_current_delay','_time_since_last_update') if isinstance(getattr(v,n,None),(float,int,np.number))}) for k,v in env._observables.items()}
def hold_target(rt):
    r=rt.v.env.env.robots[0];d=r.sim.data;site=r.eef_site_id
    return d.site_xpos[site].copy(),d.site_xmat[site].copy().reshape(3,3),d.ctrl[r._ref_joint_gripper_actuator_indexes].copy()
def hold_step(rt,target):
    robot=rt.v.env.env.robots[0];ctrl=robot.controller
    assert ctrl.use_delta and ctrl.use_ori and ctrl.impedance_mode=='fixed'
    pos,ori,grip=target;idx=robot._ref_joint_gripper_actuator_indexes
    original=ctrl.set_goal
    def set_goal(action):return original(action,set_pos=pos.copy(),set_ori=ori.copy())
    def grip_action(**kw):robot.sim.data.ctrl[idx]=grip
    with patch.object(ctrl,'set_goal',set_goal),patch.object(robot,'grip_action',grip_action):
        result=rt.v.env.step(np.zeros(7).tolist())
    np.testing.assert_allclose(ctrl.goal_pos,pos,atol=1e-9,rtol=0)
    np.testing.assert_allclose(ctrl.goal_ori,ori,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(robot.sim.data.ctrl[idx],grip)
    return result
def infer(rt,obs):
    start=time.monotonic();data=rt.baseline_generated(obs);a=np.asarray(data['action'],float)
    top=np.sort(data['logits'],axis=1)[:,-2:]
    return a,dict(inference_start_monotonic=start,inference_end_monotonic=time.monotonic(),tokens=data['tokens'].tolist(),top2_action_logits=top.tolist(),margin=(top[:,1]-top[:,0]).tolist(),latency_s=time.monotonic()-start)
def rollout(rt,case,baseline,cut,spec,study,leaf):
    key,frac,h,repeat=spec;obs=prefix(rt,case,baseline,cut);robot=rt.v.env.env.robots[0]
    witness=native(dict(physics_controller=contract(rt),camera=camera(rt,obs),sensors=sensors(rt),rng=rngs(rt),gripper=robot.gripper.current_action,mujoco_integrator_state=robot.sim.get_state().flatten(),policy=dict(language=rt.v.task.language,decode='greedy',cache='no cross-query cache',weights=type(rt.v.rt.model).__name__)))
    save_once(leaf/'fork.json',witness)
    a,info=infer(rt,obs);np.testing.assert_array_equal(a,baseline['actions'][cut])
    delta,ok=public_menu(a,key,frac)
    out=dict(episode=case['episode'],task=case['task'],init=case['init'],seed=case['seed'],t=cut,arm=key,fraction=frac,h=h,d=1,repeat=repeat,study=study,fork_sha=checksum(witness),available=bool(ok),pulse=delta.tolist(),rows=[])
    if not ok:return dict(out,reason='axis_menu_zero_feasible_radius_use_original',success=None)
    limit=300 if study=='terminal' else min(300,cut+13)
    for t in range(cut,limit):
        k=t-cut;held=0<k<=h;ts=time.monotonic()
        pre_time=float(robot.sim.data.time);pre_camera=camera(rt,obs);pos,joints=pose(rt);sensor=sensor_timing(rt)
        if k and not held:a,info=infer(rt,obs)
        if held:sent=None;query=None;dispatch=time.monotonic();new=hold_step(rt,target)
        else:
            sent=a.copy()
            if k==0:sent[:3]+=delta
            if k==0 and key!='noop':assert np.max(np.abs(sent[:3]))<=1+1e-12
            query=dict(info,action=a.tolist());dispatch=time.monotonic();new=rt.v.env.step(sent.tolist())
        obs,reward,done,_=new
        if k==0:target=hold_target(rt)
        after,joint_after=pose(rt);dt=float(robot.sim.data.time)-pre_time
        assert abs(dt-.05)<1e-9 and np.isfinite(robot.sim.data.qpos).all()
        if key=='noop' and h==0:
            np.testing.assert_array_equal(sent,baseline['actions'][t])
            if t+1<len(baseline['trace']): assert camera(rt,obs)['official']==baseline['trace'][t+1]['image_sha']
        row=dict(dispatch_monotonic=dispatch,k=k,clock=pre_time,dt=dt,sensor_clock=sensor,pre_camera=pre_camera,post_camera=camera(rt,obs),query=query,query_mask=not held,
                 resumed_query_ordinal=k-h if k>h else None,sent=sent,position_before=pos,position_after=after,joints=joint_after,joint_delta=joint_after-joints,
                 hold_target=target if held else None,held=held,goal_pos=robot.controller.goal_pos,goal_ori=robot.controller.goal_ori,
                 hold_error_mm=1000*np.linalg.norm(after-target[0]) if held else None,contact=int(robot.sim.data.ncon),actuator_control=robot.sim.data.ctrl.copy(),
                 done=bool(done),elapsed_s=time.monotonic()-ts)
        out['rows'].append(native(row))
        if k==0:out['first_contract']=fingerprint(rt,obs)
        if done:break
    out['terminal_done']=bool(done);out['success']=bool(native_success(rt.v.env,done,reward)[0]) if study=='terminal' else None
    if study=='terminal' and key=='noop' and h==0:assert out['success']==baseline['success']
    return out
def verify(records):
    forks={b['fork_sha'] for b in records};assert len(forks)==1
    first={};repeats={}
    for b in records:
        if not b['available']:continue
        e=(b['arm'],b['fraction']);fp=b['first_contract']
        assert first.setdefault(e,fp)==fp
        # Exclude wall time, retain physical clocks, commands, decoded tokens and margins.
        signature=[]
        for row in b['rows']:
            vals={k:v for k,v in row.items() if k not in ('query','elapsed_s','dispatch_monotonic')}
            vals['query']=None if row['query'] is None else {k:v for k,v in row['query'].items() if k not in ('latency_s','inference_start_monotonic','inference_end_monotonic')}
            signature.append(vals)
        record=checksum([signature,b['success']]);k=(*e,b['h'])
        assert repeats.setdefault(k,record)==record,('repeat divergence',k)
def run(stage):
    gpu_gate(check_memory=True);osmesa_gate()
    assert (V21/'audit/BLIND_HOLD.json').exists()
    protocol=json.loads((ROOT/'PROTOCOL_FREEZE_V3.json').read_text())
    for fname,sha in protocol['runner_hashes'].items():assert digest(ROOT/fname)==sha
    plan=json.loads((ROOT/'COHORT_PLAN_V3.json').read_text())
    cases=[plan['engineering']] if stage=='smoke' else plan['pilot']
    if stage!='smoke':assert (ROOT/'smoke/PASS.json').exists()
    out=ROOT/stage;out.mkdir(exist_ok=True)
    rt=Runtime();rt.root=out/'replay';rt.root.mkdir(exist_ok=True)
    try:
        for case in cases:
            bp=ROOT/'baselines'/(case['episode']+'.json.gz')
            if not bp.exists():write_gz(bp,rt.execute(case,kind='base',mode='observation_only',checkpoint_trace=True))
            base=read(bp)
            for study in (['short','terminal'] if stage=='smoke' else [stage]):
                for t in ([12] if stage=='smoke' else range(21)):
                    if not eligible(t,study):continue
                    leaf=out/case['episode']/study/f'cut{t:03d}';leaf.mkdir(parents=True,exist_ok=True)
                    if t>=len(base['actions']):
                        save_once(leaf/'CENSORED.json',dict(reason='episode_terminated_before_clock',t=t));continue
                    jobs=schedule(study,case['seed']+t)
                    if stage=='smoke':
                        jobs=[s for s in jobs if s[0]=='noop' or s[0]=='+x' and s[1]==.5]
                    records=[]
                    for n,spec in enumerate(jobs):
                        path=leaf/f'branch_{n:02d}.json.gz'
                        if not path.exists():
                            record=rollout(rt,case,base,t,spec,study,leaf)
                            record.update(code_sha=protocol['runner_hashes']['observable_candidate_runner_v3.py'],baseline_sha=digest(bp))
                            write_gz(path,record)
                        record=read(path);assert (record['arm'],record['fraction'],record['h'],record['repeat'])==spec and record['code_sha']==protocol['runner_hashes']['observable_candidate_runner_v3.py'] and record['baseline_sha']==digest(bp)
                        records.append(record)
                    verify(records)
                    save_once(leaf/'PASS.json',dict(count=len(records),unavailable=sum(not r['available'] for r in records)))
                    print('OK',stage,case['episode'],study,t,len(records),flush=True)
        save_once(out/'PASS.json',dict(stage=stage,cases=len(cases)))
    finally:
        if rt.v.env is not None:rt.v.env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('smoke','short','terminal'));stage=p.parse_args().stage
    try:run(stage)
    except Exception:
        atomic_json(ROOT/f'ERROR_{stage}.json',dict(traceback=traceback.format_exc()));raise
