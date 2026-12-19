#!/usr/bin/env python3
"""GCT V18: target-token-boundary, finite chord geometry, paired physical recovery.

Requires the frozen V10..V13 and OpenVLA runtime already validated on ModelArts.
V17 is vendored as `v17_worker.py`; older experiment directories are never changed.
V17 known failed cases are DEVELOPMENT. New init >=30 is separately labeled EXPLORATORY.
All terminal rewards require native full-horizon executions, never time-censored failures.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, pathlib, random, signal, sys, time, traceback
from collections import Counter
import numpy as np
import v17_worker as old
import v18_shape as shape

DEST=pathlib.Path('/home/ma-user/modelarts/user-job-dir')
OUT=DEST/'robot/h2_geometry/results/gct_v18_target_chord_recovery_20261116'
VERSION='v18-chord-target-boundary-v1'
SEED=2026111811
CUTS=(20,40,60)
DEV=[('task05_init029_v17',5,29),('task08_init021_v17',8,21),('task04_init025_v17',4,25),
     ('task04_init028_v17',4,28)]
ARM_NAMES=('chord_gate','boundary_fixed','minusS','geometry_stage','translation_boost','random_matched')
# The frozen V17 compatibility module will write only to the new V18 directory.
old.OUT=OUT;old.VERSION=VERSION


def dump(path,obj):return old.dump(path,obj)
def read(path):return old.read(path)
def sha(path):return old.sha(path)
def ensure_finite(a,label):
    x=np.asarray(a,dtype=float)
    if not np.isfinite(x).all():raise RuntimeError('NONFINITE_'+label)
    return x


def plan(new_per_task=2,new_init_first=30,stress_mm=15.0,include_development=True):
    if not 0<=new_per_task<=10 or new_init_first<30 or new_init_first+9>99:raise ValueError('NEW_PLAN_RANGE')
    if not 0<=stress_mm<=30:raise ValueError('STRESS_MM_0_TO_30')
    cs=[]
    if include_development:
        for i,(ep,t,ini) in enumerate(DEV):
            cs.append(dict(episode=ep+'_v18',legacy_episode=ep,task=t,init=ini,seed=old.EP_SEED+100*t+ini,
                worker=i%2,cohort='development_v17_known',stress_m=0.0,stress_axis=0))
    for task in range(10):
        inds=list(range(new_init_first,new_init_first+10));random.Random(SEED+task).shuffle(inds)
        for idx,ini in enumerate(inds[:new_per_task]):
            stress=0.0 if idx%2==0 else float(stress_mm)/1000
            cs.append(dict(episode=f'task{task:02d}_init{ini:03d}_v18'+('_stress' if stress else '_natural'),
               task=task,init=ini,seed=SEED+1000*task+ini,worker=task%2,cohort='new_exploratory',
               stress_m=stress*([1,-1][task%2]),stress_axis=task%2))
    return dict(version=VERSION,source_v13_sha=old.V13_SHA,cases=cs,
        new_init_min=new_init_first,existing_v17_episodes_development_only=True,
        new_outcomes_not_known_before_launch=True,stress_mm=stress_mm,
        arms=list(ARM_NAMES),cuts=list(CUTS),native_horizon=300)


def describe_image(a,b):
    x=np.asarray(a);y=np.asarray(b)
    if x.shape!=y.shape:return dict(shape_different=True)
    d=np.abs(x.astype(np.int16)-y.astype(np.int16))
    return dict(exact=bool(np.array_equal(x,y)),pixel_mae=float(d.mean()),
                pixel_max=int(d.max(initial=0)),fraction_changed=float(np.mean(d!=0)))


class Engine(old.Engine):
    def __init__(self,a):
        self.a=a
        self.v13,self.v12,self.v11,self.v10=old.get_v13()
        self.plan=plan(a.new_per_task,a.new_init_first,a.stress_mm,a.include_dev)
        p=OUT/'PLAN_V18.json'
        if p.exists() and read(p)!=self.plan:raise RuntimeError('V18_PLAN_MISMATCH; use new output directory or same config')
        if not p.exists():dump(p,self.plan)
        v10args=argparse.Namespace(command='run',worker=a.worker,precision='float32',hours=a.hours,max_states=0)
        self.v=self.v10.Engine(v10args)
        self.cases=[x for x in self.plan['cases'] if x['worker']==a.worker]
        if a.smoke:
            self.cases=[c for c in self.cases if c['task'] in (5,8) and c['cohort'].startswith('development')][:1]
        if a.max_episodes:self.cases=self.cases[:a.max_episodes]
        self.root=OUT/('smoke' if a.smoke else 'data')/f'worker{a.worker}'
        self.root.mkdir(parents=True,exist_ok=True)
        self.stop=False;self.start=time.monotonic();self.end_time=self.start+a.hours*3600
        self.risk=read(OUT/'V16_FROZEN_RISK.json')
        self.active_task=None;self.levels=None;self.level_ids=None

    def reset(self,c):
        obs=super().reset(c)
        if abs(c.get('stress_m',0.0))>1e-10:
            obs=self.v.runtime.perturb_object(self.v.env,'akita_black_bowl_1',int(c['stress_axis']),float(c['stress_m']))
            # Identical perturbation is applied on each baseline and every replay.
        return obs

    def checkpoint_image(self,obs):return old.native_obs_image(self.v.runtime,obs)

    def base_episode(self,c):
        f=self.root/'baseline'/f"{c['episode']}.json";af=self.root/'arrays'/f"{c['episode']}.npz"
        if f.exists() and af.exists():
            r=read(f)
            if r.get('version')==VERSION and r.get('complete'):return r
            raise RuntimeError('BASELINE_PARTIAL_EXISTS')
        self.gate_time(200)
        obs=self.reset(c)
        rows=[];actions=[];milestones={};hidden={};trace=[];last_grip=None
        done=False;reward=0
        for t in range(300):
            self.gate_time(60)
            old_geo=old.obs_geometry(self.v.env,obs)
            snap=old.snapshot(self.v.env)
            native=self.checkpoint_image(obs)
            # Exact per-step state, image, and sim time; no image refresh in nominal path.
            trace.append(dict(step=t,image_sha=old.image_sha(native),
                physics={k:v.tolist() for k,v in snap.items()},
                sim_time=float(self.v.env.sim.data.time),
                raw_image_sha=old.image_sha(np.asarray(obs['agentview_image']))))
            pred=self.prediction(obs,c)
            action,fields=old.info_from_pred(pred)
            if t in (10,20,40,60):
                h=self.hidden(obs,c,fields['tokens']);hidden[str(t)]=h
                milestones[str(t)]={'tokens':fields['tokens'],'hidden_norm':list(map(float,np.linalg.norm(h,axis=1)))}
            if t in CUTS:
                milestones[str(t)].update(dict(
                    checkpoint_qpos=snap['qpos'].tolist(),checkpoint_qvel=snap['qvel'].tolist(),
                    checkpoint_ctrl=snap['ctrl'].tolist(),image_sha=old.image_sha(native),
                    target=old_geo['target'].tolist(),goal=old_geo['goal'].tolist(),eef=old_geo['eef'].tolist(),
                    v16_risk=old.frozen_score(self.risk[str(t)],old.simple_features(rows,t))))
            obs,reward,done,_=self.v.env.step(action.tolist())
            geo_new=old.obs_geometry(self.v.env,obs)
            try:cnt=int(self.v.runtime.physical_observation(self.v.env,obs)['contact_count'])
            except Exception:cnt=-1
            rows.append(self.source_row(t,action,pred,old_geo,geo_new,cnt,last_grip))
            actions.append(action.tolist());last_grip=float(action[-1])
            if done:break
        success,src=old.native_success(self.v.env,done,reward)
        record=dict(version=VERSION,episode=c['episode'],case=c,task=c['task'],init=c['init'],seed=c['seed'],
          success=bool(success),success_source=src,terminal_done=bool(done),steps=len(actions),complete=True,
          actions=actions,rows=rows,milestones=milestones,trace=trace,cohort=c['cohort'],stress_m=c['stress_m'])
        old.persist_npz(af,**hidden)
        dump(f,record)
        old.append_jsonl(self.root/'journal.jsonl',{'phase':'base','episode':c['episode'],'success':bool(success),'steps':len(actions)})
        print('V18_BASE',c['episode'],'success',int(success),'steps',len(actions),flush=True)
        return record

    def replay_prefix(self,c,base,cut):
        if cut>=base['steps'] or str(cut) not in base['milestones']:raise RuntimeError('CUT_MISSING')
        attempts=[]
        for n in range(self.a.replay_attempts):
            if n:
                # Engineering recovery: recreate the entire LIBERO env/observable/controller objects.
                if self.v.env is not None:
                    try:self.v.env.close()
                    except Exception:pass
                self.v.env=None;self.v.current_task=None;self.active_task=None
            obs=self.reset(c);first=None;last=None;image_disagreement=[]
            for t in range(cut+1):
                ref=base['trace'][t]
                state=old.snapshot(self.v.env)
                diffs=old.state_diff({k:np.asarray(v,dtype=np.float64) for k,v in ref['physics'].items()},state)
                img=self.checkpoint_image(obs)
                exact=old.image_sha(img)==ref['image_sha']
                raw_exact=old.image_sha(np.asarray(obs['agentview_image']))==ref['raw_image_sha']
                if not exact or not raw_exact:image_disagreement.append(t)
                # V12-V13: cached images may disagree despite matched physical state.
                # For replayed actions (t<cut) image is not used for action selection.
                # For the decision at cut, make a CANONICAL FRESH observation for every arm.
                if max(diffs.values())>1e-7 and first is None:
                    first=dict(step=t,physics=diffs,image_exact=exact,raw_exact=raw_exact,
                        sim_time_difference=float(self.v.env.sim.data.time)-float(ref['sim_time']))
                if t==cut:break
                obs,_,done,_=self.v.env.step(base['actions'][t])
                if done:
                    first=first or dict(step=t,reason='PREMATURE_TERMINATION');break
            last=first
            attempts.append(dict(attempt=n,first_difference=last,
                old_cache_image_disagreements=len(image_disagreement),
                first_old_cache_disagreement=(image_disagreement[0] if image_disagreement else None)))
            if first is None:
                before=old.snapshot(self.v.env)
                self.v.env._post_process();self.v.env._update_observables(force=True)
                obs=self.v.env.env._get_observations()
                after=old.snapshot(self.v.env)
                if max(old.state_diff(before,after).values())>1e-9:
                    first=dict(step=cut,reason='CANONICAL_REFRESH_CHANGED_PHYSICS')
                else:
                    # Require the canonical decision observation to be identical across
                    # independent restarts, rather than V17's archived stale image.
                    canonical=old.image_sha(self.checkpoint_image(obs))
                    key=f'{c["episode"]}_step{cut:04d}'
                    p=self.root/'canonical_images'/f'{key}.json'
                    if p.exists() and read(p)['canonical_sha']!=canonical:
                        first=dict(step=cut,reason='CANONICAL_IMAGE_NOT_REPRODUCIBLE',
                                   expected=read(p)['canonical_sha'],actual=canonical)
                    else:
                        if not p.exists():dump(p,dict(canonical_sha=canonical,case=c,cut=cut,
                            cached_image_mismatch_steps=image_disagreement,
                            meaning='canonical fresh observation was used for all branches'))
                        return obs
        path=self.root/'replay_diagnostics'/f"{c['episode']}_step{cut:04d}.json"
        dump(path,dict(case=c,cut=cut,attempts=attempts,strict_gate=True,
          note='Never interpret replay mismatch as a failure recovery effect'))
        raise RuntimeError('V18_REPLAY_NOT_REPRODUCIBLE '+str(path))

    def level_map(self,tokens):
        ids=np.asarray(self.v.rt.action_ids,dtype=int)
        if ids.shape!=(256,):raise RuntimeError('ACTION_BIN_COUNT_NOT_256')
        if self.levels is not None and np.array_equal(self.level_ids,ids):return self.levels
        # Exact OpenVLA normalization/decoding; do not assume bin order or token sign.
        levels=np.zeros((7,256),float)
        for j in range(7):
            for i,tok in enumerate(ids):
                tt=list(map(int,tokens));tt[j]=int(tok)
                _,aa=self.v.rt.decode(np.asarray(tt,dtype=int))
                a=np.asarray(aa,dtype=float)
                if a.shape!=(7,) or not np.isfinite(a).all():raise RuntimeError('DECODE_GRID_BAD')
                levels[j,i]=a[j]
        self.levels=levels;self.level_ids=ids.copy()
        return levels

    def baseline_generated(self,obs):
        img=self.checkpoint_image(obs);ins=self.v.task.language
        rt=self.v.rt;torch=self.v.torch
        x=rt.inputs(img,ins)
        with torch.inference_mode():
            out=rt.model.generate(**x,max_new_tokens=rt.action_dim,do_sample=False,use_cache=True,
                 return_dict_in_generate=True,output_scores=True)
        if len(out.scores)!=7:raise RuntimeError('GENERATE_SCORES_NOT_SEVEN')
        tokens=np.asarray(out.sequences[0,-7:].detach().cpu().numpy(),int)
        logits=np.stack([v[0].float().index_select(-1,rt.action_index).detach().cpu().numpy() for v in out.scores])
        _,action=rt.decode(tokens)
        return dict(image=img,tokens=tokens,logits=logits,action=ensure_finite(action,'BASE_ACTION'))

    def targets(self,baseline,unit,top_k=128):
        tokens=baseline['tokens'];a0=baseline['action'];logits=baseline['logits']
        levels=self.level_map(tokens);ids=np.asarray(self.v.rt.action_ids,int)
        out=[]
        # Only axes with meaningful target displacement; retain 2 strongest to avoid wasting GPU.
        axes=np.argsort(-np.abs(unit))[:2]
        for j in axes:
            if abs(unit[j])<.1:continue
            b=int(np.where(ids==tokens[j])[0][0])
            allowed=np.argsort(logits[j])[-top_k:]
            sign=float(np.sign(unit[j]));desired=float(np.clip(a0[j]+.20*sign,-1.,1.))
            vv=[]
            for idx in allowed:
                if int(idx)==b:continue
                diff=float(levels[j,idx]-a0[j]);gap=float(logits[j,b]-logits[j,idx])
                if diff*sign<=.025:continue
                score=-abs(float(levels[j,idx])-desired)-.02*max(0,gap)-.04*abs(diff)
                vv.append((score,int(idx),gap,diff))
            if vv:
                _,tidx,gap,diff=max(vv)
                out.append(dict(axis=int(j),target_idx=tidx,target_id=int(ids[tidx]),
                    source_idx=b,source_id=int(tokens[j]),target_action_change=float(diff),
                    original_gap=float(gap),desired_action=desired))
        return out

    def target_gradient(self,img,tokens,layer,target):
        j=target['axis'];torch=self.v.torch;rt=self.v.rt;ins=self.v.task.language
        x=rt.inputs(img,ins);prefix=int(x['input_ids'].shape[1])
        pref=torch.as_tensor(tokens[:-1],device='cuda:0',dtype=torch.long).reshape(1,-1)
        x['input_ids']=torch.cat([x['input_ids'],pref],dim=1)
        if 'attention_mask' in x:x['attention_mask']=torch.cat([x['attention_mask'],torch.ones_like(pref)],dim=1)
        # Teacher forced readout anchor is exactly the one in runtime.score_fixed_prefix.
        meta=rt.score_fixed_prefix(img,ins,tokens,layers=())
        pos=prefix+int(meta['image_tokens'])-1+j
        delta=torch.zeros(4096,device='cuda:0',dtype=torch.float32,requires_grad=True)
        block=rt.model.language_model.model.layers[layer-1]
        count=[0]
        def hook(_module,_inputs,output):
            h=output[0] if isinstance(output,tuple) else output
            if pos>=h.shape[1]:raise RuntimeError('READOUT_OOB')
            new=h.clone();new[:,pos,:]=new[:,pos,:]+delta.to(new.dtype);count[0]+=1
            return (new,)+output[1:] if isinstance(output,tuple) else new
        handle=block.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                output=rt.model(**x,use_cache=False,output_hidden_states=False,return_dict=True)
                lg=output.logits[0,pos].float().index_select(-1,rt.action_index)
                margin=lg[target['target_idx']]-lg[target['source_idx']]
                grad=torch.autograd.grad(margin,delta,allow_unused=False)[0].detach().cpu().numpy()
                original=float(margin.detach().cpu())
        finally:handle.remove()
        if count!=[1] or not np.isfinite(grad).all():raise RuntimeError('GRADIENT_PATCH_MISALIGNED')
        norm=float(np.linalg.norm(grad))
        if norm<1e-7:raise RuntimeError('GRADIENT_NORM_ZERO')
        return grad/norm,dict(teacher_forced_margin=original,grad_norm=norm,
            generation_margin=float(meta['valid_logits'][j,target['target_idx']]-meta['valid_logits'][j,target['source_idx']]))

    def patched_generate(self,img,layer,axis,delta):
        rt=self.v.rt;torch=self.v.torch;ins=self.v.task.language
        x=rt.inputs(img,ins)
        block=rt.model.language_model.model.layers[layer-1]
        dd=torch.as_tensor(np.asarray(delta,np.float32),device='cuda:0')
        count=[0];patched=[0]
        def hook(_module,_inputs,output):
            v=output[0] if isinstance(output,tuple) else output
            call=count[0];count[0]+=1
            # prefill creates first action logit; cached single-token calls create j>=1 logits.
            target_call=axis
            if call!=target_call:return output
            if (axis==0 and v.shape[1]<=1) or (axis>0 and v.shape[1]!=1):
                raise RuntimeError('PATCH_CALL_POSITION_MISMATCH '+repr((axis,call,v.shape)))
            new=v.clone();new[:,-1,:]+=dd.to(new.dtype);patched[0]+=1
            return (new,)+output[1:] if isinstance(output,tuple) else new
        h=block.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                output=rt.model.generate(**x,max_new_tokens=rt.action_dim,do_sample=False,use_cache=True,
                    return_dict_in_generate=True,output_scores=True)
            tok=np.asarray(output.sequences[0,-7:].detach().cpu().numpy(),int)
            lg=np.stack([z[0].float().index_select(-1,rt.action_index).detach().cpu().numpy() for z in output.scores])
        finally:h.remove()
        if patched[0]!=1 or len(lg)!=7 or len(tok)!=7:raise RuntimeError('PATCH_HOOK_NOT_HIT_EXACTLY_ONCE '+repr((patched,count)))
        if not set(map(int,tok)).issubset(set(map(int,rt.action_ids))):raise RuntimeError('PATCHED_TOKENS_NOT_LEGAL')
        _,action=rt.decode(tok)
        return dict(tokens=tok.astype(int),logits=np.asarray(lg,float),action=ensure_finite(action,'PATCH_ACTION'))

    def make_scan(self,c,base,cut):
        obs=self.replay_prefix(c,base,cut)
        baseline=self.baseline_generated(obs)
        expected=ensure_finite(base['actions'][cut],'BASELINE_ACTION_CUT')
        if not np.allclose(baseline['action'],expected,atol=1e-6,rtol=0):
            raise RuntimeError('V18_BASE_GENERATE_DIFFERENT_FROM_ON_POLICY '+repr(float(np.max(np.abs(baseline['action']-expected)))))
        geo=old.obs_geometry(self.v.env,obs);unit,stage=shape.geometry_unit(geo)
        levels=self.level_map(baseline['tokens'])
        soft0=shape.soft_from_logits(baseline['logits'],levels)
        targets=self.targets(baseline,unit)
        scan=[];raw_logit_arrays={'baseline':baseline['logits']};grad_diagnostics=[]
        for target in targets:
            for layer in self.a.layers:
                try:
                    vec,gdiag=self.target_gradient(baseline['image'],baseline['tokens'],layer,target)
                    grad_diagnostics.append(dict(layer=layer,target=target,**gdiag))
                    if abs(gdiag['teacher_forced_margin']-gdiag['generation_margin'])>self.a.max_logit_gap_mismatch:
                        raise RuntimeError('GENERATION_TEACHER_FORCED_GAP_MISMATCH '+repr(gdiag))
                    # gradient norm normalizes to 1. 0.3 was V17's tested strength.
                    # +/- strengths measure finite response, NOT a Hessian.
                    # Minimum-norm linear boundary estimate, but never trust it alone.
                    lin_threshold=max(0.0,.2-gdiag['teacher_forced_margin'])/max(1e-7,gdiag['grad_norm'])
                    center=float(np.clip(lin_threshold,.15,1.2))
                    adaptive=[float(np.clip(center*k,.1,1.5)) for k in (.6,1.,1.5)]
                    amps=sorted(set(round(float(x),5) for x in list(self.a.alphas)+adaptive))
                    for amp in amps:
                        for sign in (-1,+1):
                            delta=vec*float(amp)*sign
                            p=self.patched_generate(baseline['image'],layer,target['axis'],delta)
                            k=f'L{layer}_a{target["axis"]}_alpha{amp:g}_s{sign:+d}'
                            raw_logit_arrays[k]=np.asarray(p['logits'],np.float32)
                            j=target['axis'];gap_after=float(p['logits'][j,target['target_idx']]-p['logits'][j,target['source_idx']])
                            gap_before=float(baseline['logits'][j,target['target_idx']]-baseline['logits'][j,target['source_idx']])
                            d=dict(layer=layer,axis=target['axis'],alpha=float(amp),sign=sign,
                                tokens=p['tokens'].tolist(),action=p['action'].tolist(),
                                soft_action=shape.soft_from_logits(p['logits'],levels).tolist(),
                                original_target_token=target['target_id'],
                                changed_token_count=int(np.sum(p['tokens']!=baseline['tokens'])),
                                logit_target_margin_before=gap_before,
                                logit_target_margin_after=gap_after,
                                logit_target_margin_change=gap_after-gap_before,
                                crossed_target=bool(p['tokens'][target['axis']]==target['target_id']),
                                source_token=target['source_id'],raw_logits_key=k)
                            scan.append(d)
                except Exception as exc:
                    grad_diagnostics.append(dict(layer=layer,target=target,error=repr(exc)))
        sel=shape.select(scan,baseline['action'],soft0,unit,min_gain=self.a.min_gain)
        if self.a.smoke and (len(targets)==0 or not any('error' not in g for g in grad_diagnostics) or len(sel['chords'])==0):
            raise RuntimeError('V18_SMOKE_NO_VALID_TARGET_GRADIENT_SYMMETRIC_SCAN')
        # Strong baseline: positive targeted gradient, fixed alpha (no geometry-shape search).
        fixed=[r for r in scan if r['sign']>0 and abs(r['alpha']-.3)<1e-8 and r['layer']==24]
        if not fixed:fixed=[r for r in scan if r['sign']>0 and r['layer']==24]
        fixed=sorted(fixed,key=lambda r:(abs(r['alpha']-.3),-shape.progress(r['action'],baseline['action'],unit)))
        boundary=fixed[0] if fixed else None
        key=f'{c["episode"]}_step{cut:04d}'
        folder=self.root/'scans'/key;folder.mkdir(parents=True,exist_ok=True)
        old.persist_npz(folder/'LOGITS.npz',**raw_logit_arrays)
        dump(folder/'SCAN.json',dict(version=VERSION,case=c,cut=cut,stage=stage,
           unit=unit.tolist(),baseline_tokens=baseline['tokens'].tolist(),baseline_action=baseline['action'].tolist(),
           baseline_soft_action=soft0.tolist(),goals=targets,gradient_diagnostics=grad_diagnostics,
           candidates=scan,chord_summary=sel['chords'],shape_selection=sel['chosen'],abstained=sel['abstained'],
           boundary_baseline=boundary,full_logits_npz='LOGITS.npz'))
        print('V18_SCAN',c['episode'],cut,'targets',len(targets),'candidates',len(scan),
              'abstain',int(sel['abstained']),flush=True)
        return read(folder/'SCAN.json')

    def arm_action(self,arm,obs,scan,base_action,c,cut,step_from_cut):
        if arm=='chord_gate':
            chosen=scan['shape_selection']
            if chosen is None:return np.asarray(base_action,float),{'abstained':True}
            return np.asarray(chosen['action'],float),{'chosen':{'layer':chosen['layer'],'axis':chosen['axis'],'alpha':chosen['alpha'],
                                            'sign':chosen['sign'],'hard_gain':chosen['hard_gain'],'scale_consistency':chosen['scale_consistency']}}
        if arm=='boundary_fixed':
            target=scan.get('boundary_baseline')
            return (np.asarray(target['action'],float),{'target':target['original_target_token']}) if target else (np.asarray(base_action,float),{'abstained':True})
        if arm=='minusS':return self.latent_action(obs,24,-1,SEED+cut)
        if arm=='geometry_stage':
            a,delta=old.transform_action('geometry_stage3',base_action,old.obs_geometry(self.v.env,obs),0,SEED+cut)
            return a,{'action_delta':delta}
        if arm=='translation_boost':
            a,delta=old.transform_action('translation_boost3',base_action,old.obs_geometry(self.v.env,obs),0,SEED+cut)
            return a,{'action_delta':delta}
        if arm=='random_matched':
            # Matched extra forward, random direction, fixed norm selected without using outcomes.
            p=self.baseline_generated(obs)
            rng=np.random.RandomState(SEED+10_000*c['task']+cut+c['init'])
            vec=rng.normal(size=4096).astype(np.float32);vec/=max(1e-12,np.linalg.norm(vec))
            candidate=self.patched_generate(p['image'],24,0,.3*vec)
            return candidate['action'],{'tokens':candidate['tokens'].tolist(),'norm':.3}
        raise ValueError('ARM_UNKNOWN '+arm)

    def canonical_noop(self,c,base,cut):
        obs=self.replay_prefix(c,base,cut)
        first_action=None;steps=0;done=False;reward=0.;first_physics={}
        for t in range(cut,300):
            self.gate_time(60)
            geo0=old.obs_geometry(self.v.env,obs) if t==cut else None
            p=self.prediction(obs,c)
            a=np.asarray(p['sent_action'],float)
            if t==cut:first_action=a.tolist()
            obs,reward,done,_=self.v.env.step(a.tolist());steps+=1
            if geo0 is not None:
                geo1=old.obs_geometry(self.v.env,obs)
                first_physics=dict(eef_target_progress_m=geo0['eef_target_dist']-geo1['eef_target_dist'],
                  target_goal_progress_m=geo0['target_goal_dist']-geo1['target_goal_dist'])
            if done:break
        success,source=old.native_success(self.v.env,done,reward)
        return dict(version=VERSION,success=bool(success),source=source,steps=steps,
            first_action=first_action,first_physics=first_physics,original_cached_success=bool(base['success']),
            canonical_refresh_at_cut=True,complete=True)

    def outcome(self,c,base,cut,arm,scan):
        obs=self.replay_prefix(c,base,cut)
        first_action=None;first_diag={};steps=0;done=False;reward=0.;first_physics={}
        for t in range(cut,300):
            self.gate_time(60)
            geo0=old.obs_geometry(self.v.env,obs) if t==cut else None
            pred=self.prediction(obs,c)
            a=np.asarray(pred['sent_action'],float)
            if t==cut:
                a,first_diag=self.arm_action(arm,obs,scan,a,c,cut,0)
                first_action=a.tolist()
            elif arm in ('geometry_stage','translation_boost') and t<cut+3:
                code='geometry_stage3' if arm=='geometry_stage' else 'translation_boost3'
                a,_=old.transform_action(code,a,old.obs_geometry(self.v.env,obs),t-cut,SEED+cut)
            obs,reward,done,_=self.v.env.step(np.asarray(a,float).tolist());steps+=1
            if geo0 is not None:
                geo1=old.obs_geometry(self.v.env,obs)
                first_physics=dict(eef_target_progress_m=geo0['eef_target_dist']-geo1['eef_target_dist'],
                  target_goal_progress_m=geo0['target_goal_dist']-geo1['target_goal_dist'])
            if done:break
        success,source=old.native_success(self.v.env,done,reward)
        return dict(version=VERSION,episode=c['episode'],task=c['task'],cut=cut,arm=arm,
           baseline_success=None,success=bool(success),
           delta_success=None,complete=True,censored=False,
           steps=steps,first_action=first_action,
           first_action_diff=float(np.linalg.norm(np.asarray(first_action)-np.asarray(base['actions'][cut]))),
           diagnostics=first_diag,first_physics=first_physics,source=source,cohort=c['cohort'],stress_m=c['stress_m'])

    def execute_checkpoint(self,c,base,cut):
        key=f'{c["episode"]}_step{cut:04d}'
        folder=self.root/'branches'/key;folder.mkdir(parents=True,exist_ok=True)
        scanfile=self.root/'scans'/key/'SCAN.json'
        if scanfile.exists():scan=read(scanfile)
        else:scan=self.make_scan(c,base,cut)
        gate=folder/'NOOP_GATE.json'
        if gate.exists():no=read(gate)
        else:
            # Canonical refreshed observation is identical on every branch.
            # Its NOOP control is a new complete rollout, NOT the original cached
            # baseline's outcome (V12-V13 established these can differ).
            no=self.canonical_noop(c,base,cut)
            no2=self.canonical_noop(c,base,cut)
            if (no['success']!=no2['success'] or no['steps']!=no2['steps'] or
                not np.allclose(no['first_action'],no2['first_action'],atol=1e-6,rtol=0)):
                dump(folder/'NOOP_REPRODUCIBILITY_ERROR.json',dict(first=no,second=no2))
                raise RuntimeError('V18_CANONICAL_NOOP_NOT_REPRODUCIBLE')
            no['repeated_twice']=True
            dump(gate,no)
        for arm in ARM_NAMES:
            if self.time_left()<180:break
            path=folder/f'{arm}.json'
            if path.exists():continue
            try:
                rec=self.outcome(c,base,cut,arm,scan)
                rec['noop_success']=bool(no['success']);rec['noop_remaining_steps']=no['steps']
                rec['baseline_success']=bool(no['success'])
                rec['delta_success']=int(rec['success'])-int(no['success'])
                rec['first_action_diff_from_canonical_noop']=float(np.linalg.norm(np.asarray(rec['first_action'])-np.asarray(no['first_action'])))
                rec['first_eef_target_progress_delta_m']=float(rec['first_physics']['eef_target_progress_m']-no['first_physics']['eef_target_progress_m'])
                rec['first_target_goal_progress_delta_m']=float(rec['first_physics']['target_goal_progress_m']-no['first_physics']['target_goal_progress_m'])
                dump(path,rec)
                print('V18_ARM',c['episode'],cut,arm,'gain',rec['delta_success'],'action_delta',round(rec['first_action_diff'],4),flush=True)
            except TimeoutError:return
            except Exception as ex:
                dump(folder/f'{arm}.error.json',dict(error=repr(ex),traceback=traceback.format_exc(limit=12)))
                print('V18_ARM_FAILED',c['episode'],cut,arm,repr(ex),flush=True)
                if self.a.smoke:raise

    def run(self):
        signal.signal(signal.SIGTERM,self.sig);signal.signal(signal.SIGINT,self.sig)
        self.v.load_model();counts=Counter()
        try:
            for c in self.cases:
                if self.stop or self.time_left()<300:break
                try:
                    base=self.base_episode(c);counts['base']+=1
                except TimeoutError:break
                except Exception as exc:
                    counts['baseline_failed']+=1
                    dump(self.root/'errors'/f'{c["episode"]}_baseline.json',{'error':repr(exc),'trace':traceback.format_exc(limit=15)})
                    print('V18_BASE_FAILED',c['episode'],repr(exc),flush=True)
                    if self.a.smoke:raise
                    continue
                # Priority: one informative t40, then t20/t60 (smoke only t40).
                for cut in ((40,) if self.a.smoke else (40,20,60)):
                    if cut>=base['steps'] or self.stop or self.time_left()<180:continue
                    try:self.execute_checkpoint(c,base,cut);counts['checkpoint']+=1
                    except TimeoutError:break
                    except Exception as exc:
                        counts['checkpoint_failed']+=1
                        dump(self.root/'errors'/f'{c["episode"]}_t{cut}_checkpoint.json',
                            {'error':repr(exc),'trace':traceback.format_exc(limit=15)})
                        print('V18_CHECKPOINT_FAILED',c['episode'],cut,repr(exc),flush=True)
                        if self.a.smoke:raise
        finally:
            try:
                if self.v.env:self.v.env.close()
            except Exception:pass
            dump(self.root/'FINAL.json',dict(worker=self.a.worker,counts=dict(counts),stopped=self.stop,
                seconds_elapsed=round(time.monotonic()-self.start,2),remaining_time=self.time_left()))
            print('V18_WORKER_END',json.dumps(dict(counts)),flush=True)
        if self.a.smoke and counts['checkpoint']<1:raise RuntimeError('V18_SMOKE_NO_VALID_PHYSICAL_CHECKPOINT')


def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    cols=sorted({k for v in rows for k in v})
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)


def report():
    roots=list((OUT/'data').glob('worker*'))
    base=[];pairs=[];errors=[];scans=[]
    for root in roots:
        for p in root.glob('baseline/*.json'):
            r=read(p);base.append(dict(episode=r['episode'],task=r['task'],cohort=r['cohort'],
                stress_m=r['stress_m'],success=int(r['success']),steps=r['steps']))
        for p in root.glob('scans/*/SCAN.json'):
            r=read(p);scans.append(dict(episode=r['case']['episode'],task=r['case']['task'],cut=r['cut'],
               cohort=r['case']['cohort'],candidates=len(r['candidates']),
               chosen=int(r['shape_selection'] is not None),
               gradients_ok=sum('error' not in x for x in r['gradient_diagnostics']),
               gradients_failed=sum('error' in x for x in r['gradient_diagnostics'])))
        for p in root.glob('branches/*/*.json'):
            if p.name=='NOOP_GATE.json' or p.name.endswith('.error.json'):continue
            r=read(p)
            if r.get('version')!=VERSION:continue
            pairs.append({k:r[k] for k in ('episode','task','cut','cohort','stress_m','arm','baseline_success','success','delta_success','first_action_diff_from_canonical_noop','first_eef_target_progress_delta_m','first_target_goal_progress_delta_m')})
        for p in list(root.glob('errors/*.json'))+list(root.glob('branches/*/*.error.json'))+list(root.glob('replay_diagnostics/*.json')):
            errors.append(dict(file=str(p),error=read(p).get('error','REPLAY_DIAGNOSTIC')))
    reportdir=OUT/'reports';reportdir.mkdir(parents=True,exist_ok=True)
    for name,rows in [('BASELINE.csv',base),('PAIRED_BRANCHES.csv',pairs),('SCANS.csv',scans),('ERRORS.csv',errors)]:csvwrite(reportdir/name,rows)
    armstats=[]
    for arm in ARM_NAMES:
        for cohort in ('development_v17_known','new_exploratory'):
            s=[x for x in pairs if x['arm']==arm and x['cohort']==cohort]
            if not s:continue
            armstats.append(dict(arm=arm,cohort=cohort,pairs=len(s),episode_count=len({x['episode'] for x in s}),
                rescued=sum(x['delta_success']>0 for x in s),harmed=sum(x['delta_success']<0 for x in s),
                delta_mean=float(np.mean([x['delta_success'] for x in s])),
                distinct_failed_episode_rescued=len({x['episode'] for x in s if x['delta_success']>0})))
    csvwrite(reportdir/'ARM_STATS.csv',armstats)
    res=dict(version=VERSION,baseline=len(base),baseline_failures=sum(not x['success'] for x in base),
       checked_checkpoints=len(scans),physical_pairs=len(pairs),errors=len(errors),
       development_episodes=sum(x['cohort']=='development_v17_known' for x in base),
       new_episodes=sum(x['cohort']=='new_exploratory' for x in base),arms=armstats)
    dump(reportdir/'SUMMARY.json',res)
    lines=['# V18 目标动作边界 + 双向有限弦恢复','',
      f'基线 {len(base)}, 失败 {res["baseline_failures"]}; 扫描检查点 {len(scans)}; 完成物理配对分支 {len(pairs)}; 错误 {len(errors)}。','',
      '本轮开发组包含已知 V17 失败案例，不是独立新测试。受控几何扰动组单独统计。',
      'BCGR 对每个目标 token/层/剂量进行正负双向连续-logit 与完整七维动作响应测量。',
      '仅在硬动作进度代理为正时执行候选；进度代理不等于未来成功率。',
      '重放异常不被计为失败结果；每个物理分支执行完整剩余 horizon。','',
      '|方法|组别|配对数|独立episode|救援分支|误伤分支|平均增益|',
      '|---|---|---:|---:|---:|---:|---:|']
    for r in armstats:
        lines.append(f"|{r['arm']}|{r['cohort']}|{r['pairs']}|{r['episode_count']}|{r['rescued']}|{r['harmed']}|{r['delta_mean']:+.3f}|")
    (reportdir/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('V18_REPORT',json.dumps({k:v for k,v in res.items() if k!='arms'},ensure_ascii=False),flush=True)


def test_all():
    shape.test()
    assert len(ARM_NAMES)==6
    pl=plan(2,30,15,True)
    assert len(pl['cases'])==24
    assert len(set(c['episode'] for c in pl['cases']))==24
    assert all(c['init']>=30 for c in pl['cases'] if c['cohort']=='new_exploratory')
    assert sum(c['cohort']=='development_v17_known' for c in pl['cases'])==4
    print('V18_MATH_AND_PLAN_TEST_OK')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('selftest','preflight','run','report'))
    p.add_argument('--worker',type=int,choices=(0,1),default=0)
    p.add_argument('--hours',type=float,default=10.)
    p.add_argument('--new-per-task',type=int,default=2)
    p.add_argument('--new-init-first',type=int,default=30)
    p.add_argument('--stress-mm',type=float,default=15.)
    p.add_argument('--no-dev',dest='include_dev',action='store_false')
    p.add_argument('--layers',type=int,nargs='+',default=[24],choices=[16,24])
    p.add_argument('--alphas',type=float,nargs='+',default=[.15,.3,.6])
    p.add_argument('--min-gain',type=float,default=.005)
    p.add_argument('--max-logit-gap-mismatch',type=float,default=1.0)
    p.add_argument('--replay-attempts',type=int,default=3)
    p.add_argument('--max-episodes',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.command=='selftest':test_all();return
    if a.command=='report':report();return
    test_all()
    if not old.V13.is_file() or sha(old.V13)!=old.V13_SHA:raise RuntimeError('VERIFIED_V13_SOURCE_MISSING_OR_CHANGED')
    if a.command=='preflight':
        print('V18_PREFLIGHT',json.dumps(dict(n_cases=len(plan(a.new_per_task,a.new_init_first,a.stress_mm,a.include_dev)['cases']),
              worker=a.worker,alphas=a.alphas,layers=a.layers,new_init_first=a.new_init_first,
              have_v16_risk=(OUT/'V16_FROZEN_RISK.json').exists())),flush=True)
        if not (OUT/'V16_FROZEN_RISK.json').exists():raise RuntimeError('RISK_JSON_NOT_INSTALLED')
        return
    if a.replay_attempts<1:raise ValueError('REPLAY_ATTEMPTS_MUST_POSITIVE')
    Engine(a).run()
if __name__=='__main__':main()
