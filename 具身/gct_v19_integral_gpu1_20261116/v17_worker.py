#!/usr/bin/env python3
"""GCT V17 nightly matched-state repair and causal-prefix hidden warning.

Only the frozen OpenVLA+LIBERO from earlier verified experiments. NO model weight updates.
New init states (>=20), native observation timestamps, full-horizon paired branches.
Outcome Y is native env.done success; geometric metrics are diagnostics, not labels.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, pathlib, random, signal, sys, time, traceback
from collections import Counter,defaultdict
import numpy as np

DEST=pathlib.Path('/home/ma-user/modelarts/user-job-dir')
ROOT=pathlib.Path('/home/ma-user/robot_coupling_20261108')
OUT=DEST/'robot/h2_geometry/results/gct_v17_overnight_repair_20261116'
V13=DEST/'robot/h2_geometry/results/gct_v13_path_isolation_fresh_20261115/gct_v13_path_isolation_worker_frozen.py'
V13_SHA='f892206e8c197f97716691e685a8eea7b5cf3611c1eaed55d4fcb7a58adacc46'
VERSION='v17-overnight-paired-causal-repair-v1'
ARM_LIST=('refresh_once','refresh_three','translation_half3','translation_boost3',
          'translation_half1','rotation_zero3','pause_one','pause_three',
          'gripper_close1','gripper_open1','gripper_flip1',
          'geometry_target3','geometry_stage3','geometry_away3',
          'brightness_plus1','brightness_minus1','noise_small1',
          'latent_plusS24','latent_minusS24','latent_random24')
CUTS=(20,40,60)
H_LAYERS=(16,24)
PREFIX_FIELDS=('command_norm','joint_action_norm','gripper_action','mean_entropy','sum_logp','min_bin_gap','eef_move_m','contact_after','gripper_flip')
EP_SEED=2026111607


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def dump(path,obj):
    p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.pending.'+str(os.getpid()))
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    with t.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,default=conv,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)

def read(path):return json.loads(pathlib.Path(path).read_text(encoding='utf8'))

def persist_npz(path,**kw):
    p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.pending.'+str(os.getpid()))
    with open(tmp,'wb') as f:
        np.savez_compressed(f,**kw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def append_jsonl(path,rec):
    p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n');f.flush()

def get_v13():
    if not V13.is_file():raise RuntimeError('VERIFIED_V13_MISSING '+str(V13))
    if sha(V13)!=V13_SHA:raise RuntimeError('VERIFIED_V13_SHA_MISMATCH; do not edit V13')
    spec=importlib.util.spec_from_file_location('v17_pinned_v13',V13)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    v12,v11,v10=m.import_verified()
    return m,v12,v11,v10

def simple_features(rows,cut):
    if len(rows)<cut:raise ValueError('V17_INCOMPLETE_CAUSAL_PREFIX')
    h=rows[:cut];out={}
    for domain,fields in [('action',PREFIX_FIELDS[:3]),('policy',PREFIX_FIELDS[3:6])]:
        for c in fields:
            x=np.asarray([float(z[c]) for z in h],float)
            if not np.isfinite(x).all():raise RuntimeError('NONFINITE_PREFIX_FEATURE '+c)
            out[f'{domain}__{c}_avg']=float(np.mean(x))
            out[f'{domain}__{c}_recent']=float(np.mean(x[-10:]))
            out[f'{domain}__{c}_trend']=float(np.mean(x[-10:])-np.mean(x[:10]))
    return out

def frozen_score(model,feat):
    k=model['features'];x=np.asarray([feat[z] for z in k],float)
    if not np.isfinite(x).all():raise RuntimeError('V16_FEATURE_NONFINITE')
    stats=np.asarray(model['imputer_statistics'],float);x=np.where(np.isnan(x),stats,x)
    x=np.clip((x-np.asarray(model['scaler_mean'],float))/np.asarray(model['scaler_scale'],float),-10,10)
    logit=float(x@np.asarray(model['coef'],float)+model['intercept'])
    risk=1./(1.+math.exp(-max(-50.,min(50.,logit))))
    return {'risk':risk,'threshold':float(model['threshold']),'alert':bool(risk>model['threshold'])}

def plan(n_per_task=4,init_first=20):
    if not 1<=n_per_task<=10:raise RuntimeError('N_PER_TASK_1_TO_10')
    if init_first<20:raise RuntimeError('NEW_INITIAL_STATES_MUST_NOT_OVERLAP_HISTORICAL_0_TO_19')
    cases=[]
    # Alternating worker GPU assignment by task; deterministic across reruns.
    for task in range(10):
        indices=list(range(init_first,init_first+10))
        random.Random(EP_SEED+task).shuffle(indices)
        for i in indices[:n_per_task]:
            cases.append({'episode':f'task{task:02d}_init{i:03d}_v17','task':task,'init':i,
              'seed':EP_SEED+100*task+i,'worker':task%2,'historical_outcome_NOT_AVAILABLE':True})
    return {'version':VERSION,'seed':EP_SEED,'episodes':len(cases),'per_task':n_per_task,'init_first':init_first,
     'excluded_historical_init_lt':20,'cuts':list(CUTS),'arms':list(ARM_LIST),
     'native_max_steps':300,'causal_continuation':True,'cases':cases,
     'no_historical_test_labels':True}

def snapshot(env):
    d=env.sim.data
    return {k:np.asarray(getattr(d,k),dtype=np.float64).copy() for k in ('qpos','qvel','ctrl')}

def state_diff(a,b):
    return {k:float(np.max(np.abs(a[k]-b[k]))) if a[k].shape==b[k].shape and a[k].size else float('inf')
            for k in ('qpos','qvel','ctrl')}

def image_sha(img):return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()

def info_from_pred(out):
    action=np.asarray(out['sent_action'],dtype=float)
    if action.shape!=(7,) or not np.isfinite(action).all():raise RuntimeError('BAD_OPENVLA_ACTION')
    v=np.asarray(out['valid_logits'],float)
    gap=np.sort(v,axis=-1)[:,-1]-np.sort(v,axis=-1)[:,-2]
    return action,{'mean_entropy':float(np.asarray(out['entropy_full_vocab'],float).mean()),
     'sum_logp':float(np.asarray(out['chosen_log_probabilities'],float).sum()),
     'min_bin_gap':float(np.min(gap)),'tokens':[int(z) for z in out['token_ids']]}

def obs_geometry(env,obs):
    eef=np.asarray(obs['robot0_eef_pos'],float)
    if eef.shape!=(3,):raise RuntimeError('EEF_XYZ_NOT_3')
    res={'eef':eef}
    for role,name in [('target','akita_black_bowl_1'),('distractor','akita_black_bowl_2'),('goal','plate_1')]:
        obj=env.env.objects_dict.get(name)
        if obj is None or not getattr(obj,'joints',[]):raise RuntimeError('GEOMETRY_OBJECT_NOT_FOUND '+name)
        q=np.asarray(env.sim.data.get_joint_qpos(obj.joints[-1]),float)
        if q.size!=7:raise RuntimeError('GEOMETRY_FREE_JOINT_EXPECTED '+name)
        res[role]=q[:3].copy()
    res['eef_target_dist']=float(np.linalg.norm(res['eef']-res['target']))
    res['eef_goal_dist']=float(np.linalg.norm(res['eef']-res['goal']))
    res['target_goal_dist']=float(np.linalg.norm(res['target']-res['goal']))
    return res

def native_success(env, done, reward):
    """Prefer LIBERO task checker over a generic time-limit done flag."""
    for obj in (env, getattr(env,'env',None)):
        if obj is None:continue
        for name in ('_check_success','check_success'):
            method=getattr(obj,name,None)
            if callable(method):
                try:return bool(method()),name
                except (TypeError,AttributeError):pass
    return bool(done and reward>0),'done_and_positive_reward_fallback'

def native_obs_image(rt,obs):
    img=np.asarray(rt.official_image(obs))
    if img.ndim!=3 or img.shape[-1]!=3:raise RuntimeError('OFFICIAL_IMAGE_INVALID')
    return img

def transform_action(arm,action,geo,step_since,seed):
    a=np.asarray(action,float).copy();orig=a.copy()
    if arm.startswith('translation_half'):
        n=3 if arm.endswith('3') else 1
        if step_since<n:a[:3]*=.5
    elif arm=='translation_boost3' and step_since<3:a[:3]*=1.4
    elif arm=='rotation_zero3' and step_since<3:a[3:6]=0
    elif arm in ('pause_one','pause_three') and step_since<(1 if arm=='pause_one' else 3):a[:6]=0
    elif arm=='gripper_close1' and step_since==0:a[-1]=-1
    elif arm=='gripper_open1' and step_since==0:a[-1]=1
    elif arm=='gripper_flip1' and step_since==0:a[-1]=-np.sign(a[-1]) if a[-1] else -1
    elif arm in ('geometry_target3','geometry_stage3','geometry_away3') and step_since<3:
        if arm=='geometry_stage3' and geo['eef_target_dist']<.055:
            vec=geo['goal']-geo['eef']
        else:vec=geo['target']-geo['eef']
        vec=vec/(max(1e-6,float(np.linalg.norm(vec))))
        if arm=='geometry_away3':vec=-vec
        a[:3]=np.clip(.55*vec,-1,1)
    elif arm=='noise_small1' and step_since==0:
        rng=np.random.RandomState(seed)
        a[:6]+=.12*rng.normal(size=6)
    a=np.clip(a,-1,1)
    if not np.isfinite(a).all():raise RuntimeError('ACTION_NONFINITE_AFTER_TRANSFORM')
    return a, float(np.linalg.norm(a-orig))

def assign_arms(case,n):
    if n<1 or n>len(ARM_LIST):raise ValueError('V17_ARMS_PER_STATE_1_TO_20')
    # Near balanced, predeclared modular permutation; independent of labels and risks.
    # Index increments on each task/episode/time pair.
    cycle=sorted(ARM_LIST)
    digits=hashlib.sha256(case.encode()).digest()
    start=int.from_bytes(digits[:4],'big')%len(cycle)
    return [cycle[(start+j*7)%len(cycle)] for j in range(n)]

def test_math():
    p=plan(2);assert len(p['cases'])==20 and len(set(c['episode'] for c in p['cases']))==20
    assert all(x['init']>=20 for x in p['cases'])
    for c in p['cases'][:4]:
        a=assign_arms(c['episode']+'_step0040',len(ARM_LIST))
        assert sorted(a)==sorted(ARM_LIST)
    act=np.array([.5,-.4,.1,.7,.2,.1,-1.])
    geo={'eef_target_dist':.5,'eef':np.array([0.,0.,0.]),'target':np.array([1.,0.,0.]),'goal':np.array([0.,1.,0.])}
    assert transform_action('translation_half3',act,geo,0,1)[0][0]==.25
    assert abs(transform_action('gripper_flip1',act,geo,0,1)[0][-1]-1)<1e-8
    rows=[dict(command_norm=1.,joint_action_norm=1.,gripper_action=-1.,mean_entropy=.2,sum_logp=-.6,min_bin_gap=1.,eef_move_m=.001,contact_after=1,gripper_flip=0) for _ in range(60)]
    feats=simple_features(rows,20);assert len(feats)==18
    assert abs(feats['policy__mean_entropy_recent']-.2)<1e-12
    assert 'noop' not in ARM_LIST
    print('V17_SELFTEST_OK',flush=True)

class Engine:
    def __init__(self,args):
        self.a=args
        self.v13,self.v12,self.v11,self.v10=get_v13()
        self.plan=plan(args.per_task,args.init_first)
        self.plan['max_arms_per_case']=args.arms_per_case
        self.plan['max_cases_per_worker']=args.max_cases
        path=OUT/'PLAN_V17.json'
        if path.exists() and read(path)!=self.plan:raise RuntimeError('V17_EXISTING_PLAN_CHANGED_REFUSE')
        if not path.exists():dump(path,self.plan)
        # Expected V10 engine handles pinned OpenVLA/runtime imports, but no V10 experiments are touched.
        v10args=argparse.Namespace(command='run',worker=args.worker,precision='float32',hours=args.hours,max_states=0)
        self.v=self.v10.Engine(v10args)
        self.cases=[x for x in self.plan['cases'] if x['worker']==args.worker]
        if args.smoke:self.cases=self.cases[:1]
        if args.max_episodes:self.cases=self.cases[:args.max_episodes]
        self.root=OUT/('smoke' if args.smoke else 'data')/f'worker{args.worker}'
        self.root.mkdir(parents=True,exist_ok=True)
        self.stop=False;self.start=time.monotonic();self.end_time=self.start+args.hours*3600
        self.risk=read(OUT/'V16_FROZEN_RISK.json')
        self.active_task=None

    def sig(self,*_):self.stop=True
    def time_left(self):return self.end_time-time.monotonic()
    def gate_time(self,minimum=60):
        if self.stop or self.time_left()<minimum:raise TimeoutError('V17_OVERNIGHT_BUDGET_REACHED_NOT_COUNTED_COMPLETE')

    def ensure_env(self,c):
        if self.active_task!=c['task']:
            if self.v.env is not None:
                try:self.v.env.close()
                except Exception:pass
            self.v.env=None;self.v.current_task=None
            self.v.setup(c)
            self.active_task=c['task']
        if c['init']>=len(self.v.initial):raise RuntimeError(f'NEW_INIT_INDEX_OUT_OF_RANGE {c["init"]} len={len(self.v.initial)}')

    def reset(self,c):
        self.ensure_env(c)
        env=self.v.env; self.v.runtime.seed_all(int(c['seed']));env.seed(int(c['seed']));env.reset()
        env.set_init_state(self.v.initial[int(c['init'])])
        obs=None
        for _ in range(10):
            obs,_,done,_=env.step([0.,0.,0.,0.,0.,0.,-1.])
            if done:raise RuntimeError('V17_WARMUP_DONE_UNEXPECTED')
        return obs

    def prediction(self,obs,c):
        return self.v.rt.predict(native_obs_image(self.v.runtime,obs),self.v.task.language)

    def hidden(self,obs,c,tokens):
        x=self.v.rt.score_fixed_prefix(native_obs_image(self.v.runtime,obs),self.v.task.language,tokens,layers=H_LAYERS)
        h=np.asarray(x['hidden'],np.float32)
        if h.shape!=(2,4096):raise RuntimeError('BAD_H_SHAPE')
        return h

    def source_row(self,step,action,pred,old_geo,new_geo,contact,grip_prev):
        state=info_from_pred(pred)[1]
        return {'step':step,'command_norm':float(np.linalg.norm(action[:3])),
          'joint_action_norm':float(np.linalg.norm(action)),
          'gripper_action':float(action[-1]),
          'mean_entropy':state['mean_entropy'],'sum_logp':state['sum_logp'],
          'min_bin_gap':state['min_bin_gap'],
          'eef_move_m':float(np.linalg.norm(new_geo['eef']-old_geo['eef'])),
          'contact_after':int(contact),
          'gripper_flip':int(grip_prev is not None and np.sign(action[-1])!=np.sign(grip_prev)),
          'eef_target_distance_m':float(new_geo['eef_target_dist']),
          'eef_goal_distance_m':float(new_geo['eef_goal_dist']),
          'target_goal_distance_m':float(new_geo['target_goal_dist']),
          'command_movement_ratio':float(np.linalg.norm(new_geo['eef']-old_geo['eef'])/max(np.linalg.norm(action[:3]),1e-5))}

    def base_episode(self,c):
        f=self.root/'baseline'/f"{c['episode']}.json"
        af=self.root/'arrays'/f"{c['episode']}.npz"
        if f.exists() and af.exists():
            p=read(f)
            if p.get('version')==VERSION and p.get('complete'):
                return p
            raise RuntimeError('BASELINE_EXISTS_INCOMPLETE_REFUSE')
        self.gate_time(150)
        obs=self.reset(c)
        actions=[];rows=[];milestones={};sample={};t_end=300;done=False;reward=0.
        last_grip=None
        for t in range(300):
            self.gate_time(60)
            pred=self.prediction(obs,c)
            act,fields=info_from_pred(pred)
            if t in (10,20,40,60):
                # Measure hidden BEFORE action t, exactly after t preceding steps.
                hcur=self.hidden(obs,c,fields['tokens']);sample[t]=hcur
                if t==10:anchor_tokens=fields['tokens']
                hfix=self.hidden(obs,c,anchor_tokens) if t!=10 else hcur
                milestones[str(t)]={'current_tokens':fields['tokens'],'margin':fields['min_bin_gap'],
                   'current_hidden_norm':[float(np.linalg.norm(x)) for x in hcur],
                   'anchor_hidden_norm':[float(np.linalg.norm(x)) for x in hfix]}
                sample[f'anchor_{t}']=hfix
            old_geo=obs_geometry(self.v.env,obs)
            snap=snapshot(self.v.env)
            raw= native_obs_image(self.v.runtime,obs)
            if t in (20,40,60):
                # Checkpoint is the state BEFORE action t and AFTER t actions.
                milestones[str(t)]=dict(checkpoint_qpos=snap['qpos'].tolist(),checkpoint_qvel=snap['qvel'].tolist(),
                  checkpoint_ctrl=snap['ctrl'].tolist(),image_sha=image_sha(raw),
                  eef=old_geo['eef'].tolist(),target=old_geo['target'].tolist(),goal=old_geo['goal'].tolist(),
                  eef_target_distance_m=old_geo['eef_target_dist'],target_goal_distance_m=old_geo['target_goal_dist'])
                if t in CUTS and t<=len(rows):
                    risk=frozen_score(self.risk[str(t)],simple_features(rows,t))
                    milestones[str(t)]['v16_risk']=risk
            obs,reward,done,info=self.v.env.step(act.tolist())
            new_geo=obs_geometry(self.v.env,obs)
            try:contact=int(self.v.runtime.physical_observation(self.v.env,obs)['contact_count'])
            except Exception:contact=-1
            rows.append(self.source_row(t,act,pred,old_geo,new_geo,contact,last_grip))
            actions.append(act.tolist());last_grip=float(act[-1])
            if done:
                t_end=t+1;break
        # Some episodes may terminate before 60; do not fabricate missing cuts.
        success,success_source=native_success(self.v.env,done,reward)
        assert t_end==len(actions)==len(rows)
        record={'version':VERSION,'episode':c['episode'],'task':c['task'],'init':c['init'],'seed':c['seed'],
           'complete':True,'success':bool(success),'success_source':success_source,'terminal_done':bool(done),'steps':int(t_end),'native_horizon':300,
           'source':'new independent on-policy rollout','rows':rows,'actions':actions,'milestones':milestones,
           'no_hidden_from_future_in_prefix':True}
        arrays={}
        for k,v in sample.items():arrays[str(k)]=np.asarray(v,np.float32)
        persist_npz(af,**arrays)
        dump(f,record)
        append_jsonl(self.root/'journal.jsonl',{'phase':'base','episode':c['episode'],'status':'OK','success':bool(success),'steps':t_end})
        return record

    def replay_prefix(self,c,base,cut):
        if cut not in CUTS or cut>=base['steps']:raise RuntimeError('CUTOFF_NOT_ELIGIBLE')
        obs=self.reset(c)
        for i in range(cut):
            action=np.asarray(base['actions'][i],float)
            obs,reward,done,info=self.v.env.step(action.tolist())
            if done:raise RuntimeError('REPLAY_PREMATURE_DONE')
        rec=base['milestones'].get(str(cut))
        if not rec:raise RuntimeError('BASELINE_MISSING_CHECKPOINT')
        old={k:np.asarray(rec['checkpoint_'+k],np.float64) for k in ('qpos','qvel','ctrl')}
        actual=snapshot(self.v.env);delta=state_diff(old,actual)
        raw=native_obs_image(self.v.runtime,obs)
        same=image_sha(raw)==rec['image_sha']
        if max(delta.values())>1e-7 or not same:
            raise RuntimeError('PREFIX_REPLAY_GATE_FAIL '+repr({'physics':delta,'native_image_exact':same}))
        return obs

    def latent_action(self,obs,layer,sign,seed):
        img=native_obs_image(self.v.runtime,obs);ins=self.v.task.language
        pred=self.v.rt.predict(img,ins)
        tokens=[int(x) for x in pred['token_ids']]
        score=self.v.rt.score_fixed_prefix(img,ins,tokens,layers=())
        lg=np.asarray(score['valid_logits'],float);pair=np.argsort(lg[0])[-2:]
        if sign=='random':
            vec=np.random.RandomState(seed).normal(size=4096).astype(np.float32)
            mm=None
        else:
            grad,mm=self.v.logit_margin_gradient(img,ins,tokens,layer,int(pair[-1]),int(pair[-2]))
            vec=np.asarray(grad,np.float32)*float(sign)
        norm=float(np.linalg.norm(vec));
        if norm<1e-7:raise RuntimeError('LATENT_DIRECTION_NORM_ZERO')
        vec=vec/norm
        torch=self.v.torch;x=self.v.rt.inputs(img,ins)
        block=self.v.rt.model.language_model.model.layers[layer-1]
        delta=torch.as_tensor(vec*0.3,device='cuda:0',dtype=torch.float32)
        count=[0]
        def hook(module,inputs,output):
            val=output[0] if isinstance(output,tuple) else output
            if val.shape[1]==1:return output
            a=val.clone();a[:,-1,:]+=delta.to(a.dtype);count[0]+=1
            return (a,)+output[1:] if isinstance(output,tuple) else a
        handle=block.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                seq=self.v.rt.model.generate(**x,max_new_tokens=self.v.rt.action_dim,do_sample=False,use_cache=True)
            toks=np.asarray(seq[0,-self.v.rt.action_dim:].detach().cpu().numpy(),dtype=int)
        finally:handle.remove()
        if count[0]!=1:raise RuntimeError('LATENT_HOOK_COUNT_NOT_ONE '+str(count))
        if not set(map(int,toks)).issubset(set(map(int,self.v.rt.action_ids))):
            raise RuntimeError('LATENT_GENERATION_NOT_ACTION_TOKENS')
        raw,act=self.v.rt.decode(toks)
        a=np.asarray(act,float)
        if a.shape!=(7,) or not np.isfinite(a).all():raise RuntimeError('LATENT_ACTION_INVALID')
        return a,{'patch_layer':layer,'patch_norm':.3,'grad_margin':mm,'tokens':toks.tolist()}

    def continue_arm(self,c,base,cut,arm,gate):
        """Matched checkpoint, independent replay. Native full terminal horizon; no censored binary rewards."""
        obs=self.replay_prefix(c,base,cut)
        changed=0;first_action=None;movement=0.;changes=[];done=False;steps=0;action_maxdev=0.
        state0=snapshot(self.v.env);img0=native_obs_image(self.v.runtime,obs)
        for t in range(cut,300):
            self.gate_time(60)
            k=t-cut;geo=obs_geometry(self.v.env,obs)
            # Fresh rendering itself does not move the physical state; use only as a controlled arm.
            if arm in ('refresh_once','refresh_three') and k<(1 if arm=='refresh_once' else 3):
                before=snapshot(self.v.env)
                self.v.env._post_process();self.v.env._update_observables(force=True)
                obs=self.v.env.env._get_observations()
                if max(state_diff(before,snapshot(self.v.env)).values())>1e-9:
                    raise RuntimeError('FRESH_OBS_CHANGED_PHYSICS')
            img=native_obs_image(self.v.runtime,obs)
            if k==0 and arm.startswith('latent_'):
                if arm=='latent_plusS24':action,diag=self.latent_action(obs,24,+1,EP_SEED+cut)
                elif arm=='latent_minusS24':action,diag=self.latent_action(obs,24,-1,EP_SEED+cut)
                else:action,diag=self.latent_action(obs,24,'random',EP_SEED+cut)
            else:
                if arm=='brightness_plus1' and k==0:img=np.clip(img.astype(np.float32)*1.1,0,255).astype(np.uint8)
                if arm=='brightness_minus1' and k==0:img=np.clip(img.astype(np.float32)*.9,0,255).astype(np.uint8)
                p=self.v.rt.predict(img,self.v.task.language)
                action=np.asarray(p['sent_action'],float)
                diag={}
                if not (arm.startswith('brightness') or arm.startswith('refresh')):
                    action,changed_abs=transform_action(arm,action,geo,k,EP_SEED+cut+c['init'])
                    if changed_abs>1e-9:changed+=1
            if arm=='noop':
                expected=np.asarray(base['actions'][t],float)
                action_maxdev=max(action_maxdev,float(np.max(np.abs(action-expected))))
                if action_maxdev>1e-5:raise RuntimeError('NOOP_ACTION_DRIFT '+str((t,action_maxdev)))
            if first_action is None:first_action=action.tolist()
            prev=np.asarray(obs['robot0_eef_pos'],float)
            obs,reward,done,info=self.v.env.step(action.tolist())
            movement+=float(np.linalg.norm(np.asarray(obs['robot0_eef_pos'],float)-prev))
            steps+=1
            if k<6:changes.append({'step':t,'action':action.tolist(),'origin':'policy_with_arm','diagnostics':diag})
            if done:break
        success,success_source=native_success(self.v.env,done,reward)
        outcome={'version':VERSION,'episode':c['episode'],'task':c['task'],'init':c['init'],
          'cut':cut,'arm':arm,'success':bool(success),'terminal_done':bool(done),
          'success_source':success_source,'noop_action_max_abs':action_maxdev,'remaining_steps':steps,
          'first_action':first_action,
          'first_action_delta_l2':float(np.linalg.norm(np.asarray(first_action,float)-np.asarray(base['actions'][cut],float))),
          'changed_actions_count':changed,'eef_path_length_m':movement,
          'first_six_steps':changes,'matched_prefix':True,'native_horizon':300,
          'censored':False,'risk_at_cut':base['milestones'][str(cut)]['v16_risk'],
          'baseline_original_success':bool(base['success']), 'baseline_original_steps':base['steps']}
        return outcome

    def run_branch(self,c,base,cut):
        key=f"{c['episode']}_step{cut:04d}"
        folder=self.root/'branches'/key; folder.mkdir(parents=True,exist_ok=True)
        gate_file=folder/'gate.json'
        if gate_file.exists():gate=read(gate_file)
        else:
            # Full on-policy restart from same time. This must match archived baseline exactly.
            g=self.continue_arm(c,base,cut,'noop',None)
            if g['success']!=base['success'] or g['remaining_steps']!=base['steps']-cut:
                dump(folder/'GATE_FAILED.json',{'original':base['success'],'replay':g['success']})
                raise RuntimeError('PAIRED_BASELINE_OUTCOME_NOT_REPRODUCIBLE')
            gate={'version':VERSION,'matched':True,'cut':cut,'episode':c['episode'],
                  'baseline_success':bool(g['success']),'baseline_steps_remaining':g['remaining_steps'],
                  'risk':g['risk_at_cut']}
            dump(gate_file,gate)
        arms=(['refresh_once','translation_half1'] if self.a.smoke else assign_arms(key,self.a.arms_per_case))
        for arm in arms:
            if self.time_left()<300:break
            dest=folder/f'{arm}.json'
            if dest.exists():
                if read(dest).get('version')==VERSION:continue
                raise RuntimeError('INCOMPLETE_BRANCH_REFUSE_OVERWRITE')
            try:
                r=self.continue_arm(c,base,cut,arm,gate)
                r['control_success']=bool(gate['baseline_success']);r['delta_success']=int(r['success'])-int(gate['baseline_success'])
                dump(dest,r)
                append_jsonl(self.root/'journal.jsonl',{'phase':'branch','episode':c['episode'],'cut':cut,'arm':arm,
                      'status':'OK','baseline_success':r['control_success'],'arm_success':r['success']})
                print('V17_BRANCH_OK',c['episode'],cut,arm,'benefit',r['delta_success'],flush=True)
            except TimeoutError:
                return
            except Exception as e:
                dump(folder/f'{arm}.error.json',{'error':repr(e),'traceback':traceback.format_exc(limit=10)})
                print('V17_BRANCH_FAILED',c['episode'],cut,arm,repr(e),flush=True)
                if self.a.smoke:raise

    def run(self):
        signal.signal(signal.SIGTERM,self.sig);signal.signal(signal.SIGINT,self.sig)
        self.v.load_model()
        counts=Counter();data={}
        try:
            for c in self.cases:
                if self.time_left()<300 or self.stop:break
                try:
                    data[c['episode']]=self.base_episode(c)
                    counts['baseline']+=1
                    print('V17_BASE_OK',c['episode'],'success',data[c['episode']]['success'],flush=True)
                except Exception as e:
                    counts['baseline_failed']+=1
                    dump(self.root/'errors'/f"{c['episode']}.json",{'error':repr(e),'traceback':traceback.format_exc(limit=15)})
                    print('V17_BASE_FAILED',c['episode'],repr(e),flush=True)
                    if self.a.smoke:raise
            # Prefer t40 primary first, then early t20 and late t60. Each pass spreads arms
            # across tasks and episodes before exhausting the overnight budget.
            for cut in ((20,) if self.a.smoke else (40,20,60)):
                for c in self.cases:
                    if self.stop or self.time_left()<300:break
                    base=data.get(c['episode'])
                    if base is None:
                        f=self.root/'baseline'/f"{c['episode']}.json"
                        if f.is_file():base=read(f)
                    if base is None or cut>=base['steps']:continue
                    try:
                        self.run_branch(c,base,cut);counts['checkpoint']+=1
                    except Exception as e:
                        counts['checkpoint_failed']+=1
                        dump(self.root/'errors'/f"{c['episode']}_step{cut:04d}.json",
                             {'error':repr(e),'traceback':traceback.format_exc(limit=14)})
                        print('V17_CHECKPOINT_FAILED',c['episode'],cut,repr(e),flush=True)
                        if self.a.smoke:raise
                if self.stop or self.time_left()<300:break
        finally:
            if self.v.env is not None:
                try:self.v.env.close()
                except Exception:pass
            dump(self.root/'final.json',{'counts':dict(counts),'worker':self.a.worker,'time':time.time(),
                 'completed':not self.stop,'remaining_minutes':max(0,int(self.time_left()//60))})
            print('V17_WORKER_END',json.dumps(dict(counts)),flush=True)
        if self.a.smoke:
            if counts['baseline']<1 or counts['checkpoint']<1:
                raise RuntimeError('V17_REAL_PHYSICAL_SMOKE_INCOMPLETE')


def write_csv(path,rows):
    p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def auc_ranks(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float)
    if len(set(y))<2:return None
    m,n=int(y.sum()),int((1-y).sum());cnt=0.
    for a in p[y==1]:cnt+=float(np.sum(a>p[y==0])+.5*np.sum(a==p[y==0]))
    return cnt/(m*n)

def auprc(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float)
    if y.sum()==0:return None
    order=np.argsort(-p,kind='stable');z=y[order]
    tp=np.cumsum(z);den=np.arange(1,len(z)+1)
    return float(np.sum((tp/den)[z==1])/int(y.sum()))

def report():
    d=OUT/'data';rdir=OUT/'reports';rdir.mkdir(parents=True,exist_ok=True)
    baselines=[];warnings=[];branches=[];errors=[]
    for p in sorted(d.glob('worker*/baseline/*.json')):
        b=read(p);baselines.append({'episode':b['episode'],'task':b['task'],'init':b['init'],
          'steps':b['steps'],'failure':int(not b['success']),'success':int(b['success'])})
        a=OUT/'data'/f"worker{b['task']%2}"/'arrays'/f"{b['episode']}.npz"
        with np.load(a,allow_pickle=False) as z:
            for cut in CUTS:
                if str(cut) not in b['milestones']:continue
                m=b['milestones'][str(cut)];r=m['v16_risk'];geom=m
                # Causally aligned hidden readout at precisely the cutoff.
                pre=str(cut)
                key='anchor_'+pre
                h=np.asarray(z[key]) if key in z else np.zeros((2,4096),np.float32)
                h10=np.asarray(z['anchor_10']) if 'anchor_10' in z else np.zeros_like(h)
                delta=h-h10
                hv={}
                for i,layer in enumerate(H_LAYERS):
                    hv[f'hidden_l{layer}_norm']=float(np.linalg.norm(h[i]))
                    hv[f'hidden_l{layer}_drift_norm']=float(np.linalg.norm(delta[i]))
                    hv[f'hidden_l{layer}_drift_cos']=float(h[i]@h10[i]/max(1e-8,np.linalg.norm(h[i])*np.linalg.norm(h10[i])))
                recent=b['rows'][max(0,cut-10):cut]
                start_rows=b['rows'][:10]
                emove=np.asarray([x['eef_move_m'] for x in recent],float)
                cmd=np.asarray([x['command_norm'] for x in recent],float)
                checkpoint_progress={
                    'eef_target_progress_recent':float(start_rows[-1]['eef_target_distance_m']-recent[-1]['eef_target_distance_m']),
                    'target_goal_progress_recent':float(start_rows[-1]['target_goal_distance_m']-recent[-1]['target_goal_distance_m']),
                    'recent_motion_per_command':float(np.mean(emove/np.maximum(cmd,1e-4))),
                    'recent_stall_fraction':float(np.mean(emove<.0005))}
                warnings.append({'episode':b['episode'],'task':b['task'],'cut':cut,'failure':int(not b['success']),
                   'v16_risk':r['risk'],'v16_alert':int(r['alert']),
                   'eef_target_dist':geom['eef_target_distance_m'],
                   'target_goal_dist':geom['target_goal_distance_m'],**hv,**checkpoint_progress})
    for p in sorted(d.glob('worker*/branches/*/*.json')):
        if p.name=='gate.json':continue
        if p.name.endswith('.error.json'):continue
        r=read(p);branches.append({'episode':r['episode'],'task':r['task'],'cut':r['cut'],'arm':r['arm'],
           'baseline_success':int(r['control_success']),'arm_success':int(r['success']),
           'delta_success':int(r['delta_success']),'remaining_steps':r['remaining_steps'],
           'risk':r['risk_at_cut']['risk'],'alert':int(r['risk_at_cut']['alert']),
           'first_action_delta_l2':r['first_action_delta_l2'],'changed_actions_count':r['changed_actions_count']})
    for p in sorted(d.glob('worker*/errors/*.json')):errors.append({'file':str(p),'error':read(p).get('error')})
    for p in sorted(d.glob('worker*/branches/*/*.error.json')):errors.append({'file':str(p),'error':read(p).get('error')})
    write_csv(rdir/'BASELINE_EPISODES.csv',baselines)
    write_csv(rdir/'ONLINE_WARNING_FEATURES.csv',warnings)
    write_csv(rdir/'PAIRED_PHYSICAL_BRANCHES.csv',branches)
    write_csv(rdir/'FAILURES.csv',errors)
    arms=[]
    for arm in ARM_LIST:
        b=[x for x in branches if x['arm']==arm]
        if b:
            arms.append({'arm':arm,'pairs':len(b),'tasks':len({x['task'] for x in b}),
               'benefits':sum(x['delta_success']>0 for x in b),
               'harms':sum(x['delta_success']<0 for x in b),
               'paired_delta_success':float(np.mean([x['delta_success'] for x in b])),
               'high_risk_pairs':sum(x['alert'] for x in b)})
    write_csv(rdir/'ARM_SUMMARY_EXPLORATORY.csv',arms)
    wr=[]
    for cut in CUTS:
        b=[r for r in warnings if r['cut']==cut]
        if b:
            y=np.asarray([r['failure'] for r in b],int);p=np.asarray([r['v16_risk'] for r in b],float)
            wr.append({'cut':cut,'episodes':len(b),'failed':int(y.sum()),'auroc':auc_ranks(y,p),
             'auprc':auprc(y,p),'alerts_fail':int(sum(r['v16_alert'] and r['failure'] for r in b)),
             'alerts_success':int(sum(r['v16_alert'] and not r['failure'] for r in b))})
    write_csv(rdir/'FROZEN_V16_PROSPECTIVE_METRICS.csv',wr)
    summary={'episodes':len(baselines),'failed':sum(x['failure'] for x in baselines),
      'matched_branch_rows':len(branches),'unique_checkpoint_pairs':len({(x['episode'],x['cut']) for x in branches}),
      'distinct_arms_tested':len({x['arm'] for x in branches}),
      'errors':len(errors),'models_are_frozen':True,'pre_registered_arms':list(ARM_LIST),
      'caveat':'Interventions exploratory; multiple-arm selection is not an independently confirmed policy. State replay gates required.'}
    dump(rdir/'SUMMARY.json',summary)
    lines=['# V17 overnight: pre-registered multi-hypothesis causal physical repairs','',
       'Baselines: '+str(len(baselines))+', failures: '+str(summary['failed']),
       'Matched branch outcomes: '+str(len(branches))+', tested arm types: '+str(summary['distinct_arms_tested']),
       'Errors: '+str(len(errors)), '',
       'Every branch independently replays the native prefix and must pass qpos/qvel/ctrl and native image parity.',
       'The no-op continuation gate must reproduce baseline terminal success before any intervention is counted.',
       'V16 failure risk is frozen on the historic 200 episodes; new experiment episodes use previously unused initial states.',
       'Warning scores use only action, policy and physical observations available before the cutoff.',
       'All arm trials share a native 300-step task horizon; no truncated non-success is reported as failure.',
       '', '## Pre-registered arm results (exploratory, NOT independently confirmed winner)',
       '| arm | pairs | task clusters | improvements | harms | mean paired success delta |',
       '|---|---:|---:|---:|---:|---:|']
    for a in sorted(arms,key=lambda x:x['arm']):
        lines.append(f"| {a['arm']} | {a['pairs']} | {a['tasks']} | {a['benefits']} | {a['harms']} | {a['paired_delta_success']:+.4f} |")
    lines+=['','## Frozen V16 risk: unseen episodes','| cutoff | episodes | failures | AUROC | failure AUPRC | alerts on failures | alerts on successes |',
      '|---:|---:|---:|---:|---:|---:|---:|']
    for x in wr:
        lines.append(f"| {x['cut']} | {x['episodes']} | {x['failed']} | {x['auroc'] if x['auroc'] is not None else 'N/A'} | {x['auprc'] if x['auprc'] is not None else 'N/A'} | {x['alerts_fail']} | {x['alerts_success']} |")
    lines+=['','This is a prospective multihypothesis screening experiment; compare mechanisms on identical checkpoint populations.',
      'A future locked independent confirmation is required before attributing improvement to a selected repair.',
      'The hidden features collected here are not an already validated causal failure-attribution function.',
      'No use of baseline terminal labels to select arms or risk thresholds.']
    (rdir/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('V17_REPORT',json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('selftest','preflight','run','report'))
    p.add_argument('--worker',type=int,default=0,choices=(0,1));p.add_argument('--smoke',action='store_true')
    p.add_argument('--hours',type=float,default=10.);p.add_argument('--per-task',type=int,default=4)
    p.add_argument('--init-first',type=int,default=20);p.add_argument('--arms-per-case',type=int,default=6)
    p.add_argument('--max-cases',type=int,default=0);p.add_argument('--max-episodes',type=int,default=0)
    a=p.parse_args()
    if a.command=='selftest':test_math();return
    if a.command=='report':report();return
    v13,v12,v11,v10=get_v13()
    pl=plan(a.per_task,a.init_first)
    if a.command=='preflight':
        d=OUT/'V16_FROZEN_RISK.json'
        if not d.is_file():raise RuntimeError('V17_V16_RISK_JSON_NOT_INSTALLED')
        fm=read(d)
        assert set(fm)=={'20','40','60'}
        for q in fm.values():
            if len(q['coef'])!=len(q['features']) or len(q['scaler_scale'])!=len(q['features']):
                raise RuntimeError('V17_RISK_DIMENSIONS')
        print('V17_PREFLIGHT_OK',json.dumps({'episodes':pl['episodes'],'new_init_from':a.init_first,
               'new_init_max':a.init_first+9,'arms':len(ARM_LIST),'cuts':CUTS,
               'workers':{'0':pl['episodes']//2,'1':pl['episodes']//2},
               'V13_pinned':V13_SHA}),flush=True);return
    try:Engine(a).run()
    except Exception as e:
        print('V17_FATAL',repr(e),traceback.format_exc(limit=20),file=sys.stderr,flush=True);raise

if __name__=='__main__':main()
