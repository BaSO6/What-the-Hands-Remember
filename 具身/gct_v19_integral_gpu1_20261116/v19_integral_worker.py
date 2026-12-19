#!/usr/bin/env python3
"""V19 Integral-GPU1: honest prospective failure prediction + paired intervention.

One NVIDIA physical GPU1 only (CUDA_VISIBLE_DEVICES=1; logical cuda:0).
All risk weights and thresholds frozen from V16; all labels withheld until report.
Full-state replay gate and canonical fresh visual observation from audited V18.
Original on-policy and canonical no-op remain distinct estimands.
V19 does NOT modify or use outcomes from V18 when choosing new actions.
"""
from __future__ import annotations
import argparse, csv, json, os, pathlib, random, signal, time, traceback, hashlib
from collections import Counter
import numpy as np
import v18_worker as v18
import v19_integral as integ

DEST=pathlib.Path('/home/ma-user/modelarts/user-job-dir')
OUT=DEST/'robot/h2_geometry/results/gct_v19_integral_gpu1_20261116'
VERSION='v19-integrated-risk-prospective-gpu1-v1'
SEED=2026111927
CUTS=(40,20,60)
ARMS=('geometry_stage','bounded_geometry')

v18.OUT=OUT
v18.VERSION=VERSION
v18.ARM_NAMES=ARMS
v18.old.OUT=OUT
v18.old.VERSION=VERSION


def plan(new_per_task=2,new_init_first=40,stress_mm=15.,include_development=True):
    if not 1<=new_per_task<=4 or new_init_first!=40 or new_init_first+9>49:
        raise ValueError('V19_INIT40_TO49_ONLY_ALREADY_SEPARATE_FROM_V17_V18')
    if not 0<=stress_mm<=30:raise ValueError('STRESS_MM_INVALID')
    cases=[]
    if include_development:
        legacy='task05_init029_v17'
        cases.append(dict(episode=legacy+'_v19_integral_smoke',legacy_episode=legacy,task=5,init=29,
             seed=v18.old.EP_SEED+500+29,worker=1,cohort='development_v17_known_smoke',stress_m=0.,stress_axis=0))
    for task in range(10):
        candidates=list(range(new_init_first,new_init_first+10))
        random.Random(SEED+task).shuffle(candidates)
        for i,ini in enumerate(candidates[:new_per_task]):
            stress=0. if i%2==0 else float(stress_mm)/1000*(1 if task%2==0 else -1)
            cases.append(dict(episode=f'task{task:02d}_init{ini:03d}_v19_integral_'+('stress' if stress else 'natural'),
                task=task,init=ini,seed=SEED+1000*task+ini,worker=1,
                cohort='new_prospective',stress_m=stress,stress_axis=task%2))
    return dict(version=VERSION,experiment='prospective accumulated failure risk and paired intervention',
                source_v13_sha=v18.old.V13_SHA,cases=cases,arms=list(ARMS),cuts=list(CUTS),
                primary_cut=40,secondary_cuts=[20,60],single_physical_gpu=1,
                all_test_episode_labels_unknown_at_design=True,
                fixed_model_source='V16 200 historical episodes, frozen',
                new_init_indices_start=new_init_first,initial_state_count_expected_min=50)

v18.plan=plan


class Engine(v18.Engine):
    def __init__(self,a):
        if a.worker != 1:raise RuntimeError('PHYSICAL_GPU1_ONLY')
        super().__init__(a)
        self.integ=integ.FrozenIntegral(OUT)
        if a.smoke:
            matches=[c for c in self.cases if c['cohort']=='development_v17_known_smoke']
            if len(matches)!=1:raise RuntimeError('SMOKE_CASE_MISSING')
            self.cases=matches
        else:
            self.cases=[c for c in self.cases if c['cohort']=='new_prospective']
        if a.max_episodes:self.cases=self.cases[:a.max_episodes]

    def score_files(self,c,base):
        dst=self.root/'risk'/f"{c['episode']}.json"
        if dst.exists():return v18.read(dst)
        out={}
        for cut in (5,10,20,40,60):
            if cut<=len(base['rows']):
                z=self.integ.scoring(base['rows'],c['task'],cut)
                oldrisk=base.get('milestones',{}).get(str(cut),{}).get('v16_risk')
                if isinstance(oldrisk,dict) and 'risk' in oldrisk:
                    z['v16_action_policy_risk']=float(oldrisk['risk'])
                    z['thresholds']['v16_action_policy']=float(oldrisk['threshold'])
                    z['alerts']['v16_action_policy']=bool(oldrisk['alert'])
                out[str(cut)]=z
        rec=dict(version=VERSION,episode=c['episode'],task=c['task'],cohort=c['cohort'],
            source='prefix_actions_0_to_cut_minus_1_only',frozen_V16_params=True,
            rows_available=len(base['rows']),scores=out)
        v18.dump(dst,rec)
        return rec

    def _bounded_action(self,a,geo,max_norm=.25):
        orig=np.asarray(a,float);out=orig.copy()
        # One step only, only XYZ translation; no gripper, no rotation edits.
        v=geo['goal']-geo['eef'] if geo['eef_target_dist']<.055 else geo['target']-geo['eef']
        v=v/max(1e-9,float(np.linalg.norm(v)))
        desired=np.clip(.55*v,-1.,1.)
        delta=desired-orig[:3]
        l2=float(np.linalg.norm(delta))
        if l2>max_norm:delta=delta*(max_norm/l2)
        out[:3]=np.clip(orig[:3]+delta,-1.,1.)
        assert np.array_equal(out[3:],orig[3:]) and np.linalg.norm(out-orig)<max_norm+1e-6
        return out

    def rollout(self,c,base,cut,arm):
        obs=self.replay_prefix(c,base,cut)
        actions=[];rows=[];progress=[];done=False;reward=0.;prev_grip=float(base['actions'][cut-1][-1]) if cut>0 else None
        first_cached_action=np.asarray(base['actions'][cut],float)
        for t in range(cut,300):
            self.gate_time(80)
            oldgeo=v18.old.obs_geometry(self.v.env,obs)
            pred=self.prediction(obs,c)
            nominal=np.asarray(pred['sent_action'],float)
            a=nominal.copy()
            step=t-cut
            if arm=='geometry_stage' and step<3:
                a,_=v18.old.transform_action('geometry_stage3',nominal,oldgeo,step,SEED+cut)
            elif arm=='bounded_geometry' and step==0:
                a=self._bounded_action(nominal,oldgeo)
            elif arm not in ('noop','geometry_stage','bounded_geometry'):
                raise ValueError('UNKNOWN_ARM '+arm)
            if not np.isfinite(a).all():raise RuntimeError('NONFINITE_ACTION')
            obs,reward,done,_=self.v.env.step(a.tolist())
            newgeo=v18.old.obs_geometry(self.v.env,obs)
            try:contact=int(self.v.runtime.physical_observation(self.v.env,obs)['contact_count'])
            except Exception:contact=-1
            r=self.source_row(t,a,pred,oldgeo,newgeo,contact,prev_grip)
            r.update(dict(action=a.tolist(),nominal_action=nominal.tolist(),
                stage_progress_m=float((oldgeo['target_goal_dist']-newgeo['target_goal_dist'])
                   if oldgeo['eef_target_dist']<.055 else (oldgeo['eef_target_dist']-newgeo['eef_target_dist'])),
                change_l2=float(np.linalg.norm(a-nominal))))
            actions.append(a.tolist());rows.append(r)
            prev_grip=float(a[-1])
            if done:break
        success,source=v18.old.native_success(self.v.env,done,reward)
        return dict(version=VERSION,episode=c['episode'],task=c['task'],init=c['init'],
            cohort=c['cohort'],stress_m=c['stress_m'],cut=cut,arm=arm,
            complete=True,censored=False,success=bool(success),source=source,
            remaining_steps=len(actions),first_action=actions[0],
            first_action_diff_from_original_cached=float(np.linalg.norm(np.asarray(actions[0])-first_cached_action)),
            rows=rows,first_step_progress_m=rows[0]['stage_progress_m'],
            action_modified_steps=sum(r['change_l2']>1e-8 for r in rows),
            action_edit_l2_first=rows[0]['change_l2'],
            action_edit_l2_total=float(sum(r['change_l2'] for r in rows)),
            used_prediction_until_cut_only=True)

    def execute_checkpoint(self,c,base,cut):
        key=f"{c['episode']}_step{cut:04d}"
        root=self.root/'branches'/key;root.mkdir(parents=True,exist_ok=True)
        sp=self.root/'risk'/f"{c['episode']}.json"
        score=v18.read(sp)['scores'][str(cut)]
        no_path=root/'NOOP_GATE.json'
        if no_path.exists():no=v18.read(no_path)
        else:
            first=self.rollout(c,base,cut,'noop')
            second=self.rollout(c,base,cut,'noop')
            comp=abs(first['remaining_steps']-second['remaining_steps'])
            da=float(np.max(np.abs(np.asarray(first['first_action'])-second['first_action'])))
            d1=[r['eef_target_distance_m'] for r in first['rows'][:10]]
            d2=[r['eef_target_distance_m'] for r in second['rows'][:10]]
            phys=float(np.max(np.abs(np.asarray(d1)-np.asarray(d2)))) if len(d1)==len(d2) else float('inf')
            if first['success']!=second['success'] or comp or da>1e-6 or phys>1e-5:
                v18.dump(root/'NOOP_REPRODUCIBILITY_ERROR.json',dict(
                    first=first,second=second,steps_diff=comp,action_gap=da,physical_gap=phys))
                raise RuntimeError('V19_CANONICAL_NOOP_NOT_REPRODUCIBLE')
            no=dict(first,repeated_twice=True,comparison=dict(steps_diff=comp,
                       first_action_max_diff=da,first_10_steps_eef_distance_max_diff_m=phys),
                    original_cached_success=bool(base['success']),
                    canonical_baseline_changed=bool(first['success']!=base['success']))
            v18.dump(no_path,no)
        for arm in ARMS:
            if self.time_left()<220:break
            p=root/(arm+'.json')
            if p.exists():continue
            try:
                z=self.rollout(c,base,cut,arm)
                z['noop_success']=bool(no['success'])
                z['delta_success']=int(z['success'])-int(no['success'])
                z['first_action_diff_from_canonical_noop']=float(np.linalg.norm(np.asarray(z['first_action'])-np.asarray(no['first_action'])))
                z['first_step_progress_delta_m']=float(z['first_step_progress_m']-no['first_step_progress_m'])
                v18.dump(p,z)
                print('V19_ARM',c['episode'],cut,arm,'gain',z['delta_success'],
                    'first_delta',round(z['first_action_diff_from_canonical_noop'],5),flush=True)
            except TimeoutError:raise
            except Exception as e:
                v18.dump(root/(arm+'.error.json'),dict(error=repr(e),traceback=traceback.format_exc(limit=16)))
                print('V19_ARM_ERROR',c['episode'],cut,arm,repr(e),flush=True)
                if self.a.smoke:raise
        ready=all((root/(a+'.json')).is_file() for a in ARMS)
        if ready:
            rows=[]
            for arm in ARMS:
                z=v18.read(root/(arm+'.json'))
                rows.append(dict(arm=arm,success=int(z['success']),gain=z['delta_success']))
            v18.dump(root/'POLICIES.json',dict(
                original_cached_success=bool(base['success']),canonical_noop_success=bool(no['success']),
                cut=cut,score=score,potential_outcomes=rows,
                frozen_rules={k:dict(alert=bool(v),threshold=score['thresholds'][k]) for k,v in score['alerts'].items()},
                causal_intervention_from_identical_replay=True,
                policy_cost_reuses_same_full_physical_potential_outcomes=True))
        print('V19_CHECKPOINT',c['episode'],cut,'canonical_success',int(no['success']),
            'alerts',score['alerts'],'finished',int(ready),flush=True)

    def _attempt_checkpoint(self,c,base,cut,counts):
        if cut>=base['steps'] or self.stop or self.time_left()<240:return
        cp=self.root/'branches'/f"{c['episode']}_step{cut:04d}"/'POLICIES.json'
        if cp.exists():return
        try:
            self.execute_checkpoint(c,base,cut)
            if cp.exists():counts['completed_checkpoints']+=1
        except TimeoutError:raise
        except Exception as e:
            counts['checkpoint_errors']+=1
            v18.dump(self.root/'errors'/f"{c['episode']}_t{cut}_checkpoint.json",
                     dict(error=repr(e),traceback=traceback.format_exc(limit=16)))
            print('V19_CHECKPOINT_ERROR',c['episode'],cut,repr(e),flush=True)
            if self.a.smoke:raise

    def run(self):
        signal.signal(signal.SIGTERM,self.sig);signal.signal(signal.SIGINT,self.sig)
        self.v.load_model();counts=Counter()
        try:
            # PRIORITY 1: all new independent episodes at t40, then optional
            # secondary cut20/60 for predeclared first cases. This avoids
            # spending the single-GPU budget on early secondary replicates.
            for c in self.cases:
                if self.stop or self.time_left()<320:break
                try:
                    base=self.base_episode(c)
                    counts['baseline_valid']+=1
                    self.score_files(c,base)
                    self._attempt_checkpoint(c,base,40,counts)
                except TimeoutError:break
                except Exception as e:
                    counts['baseline_or_worker_errors']+=1
                    v18.dump(self.root/'errors'/f"{c['episode']}_primary.json",
                             dict(error=repr(e),traceback=traceback.format_exc(limit=16)))
                    print('V19_PRIMARY_ERROR',c['episode'],repr(e),flush=True)
                    if self.a.smoke:raise
            if not self.a.smoke:
                for c in self.cases[:self.a.extra_cuts]:
                    if self.stop or self.time_left()<310:break
                    bp=self.root/'baseline'/f"{c['episode']}.json"
                    if not bp.exists():continue
                    base=v18.read(bp)
                    for cut in (20,60):
                        if self.stop or self.time_left()<240:break
                        try:self._attempt_checkpoint(c,base,cut,counts)
                        except TimeoutError:break
        finally:
            try:
                if self.v.env:self.v.env.close()
            except Exception:pass
            done_base=len(list((self.root/'baseline').glob('*.json')))
            done_cuts=len(list((self.root/'branches').glob('*/POLICIES.json')))
            eligible=[c for c in self.cases if
                (self.root/'baseline'/f"{c['episode']}.json").exists() and
                v18.read(self.root/'baseline'/f"{c['episode']}.json")['steps']>40]
            n_primary=sum((self.root/'branches'/f"{c['episode']}_step0040"/'POLICIES.json').exists() for c in eligible)
            secondary_eligible=[(c,cut) for c in self.cases[:self.a.extra_cuts] for cut in (20,60)
                if (self.root/'baseline'/f"{c['episode']}.json").exists() and
                v18.read(self.root/'baseline'/f"{c['episode']}.json")['steps']>cut]
            n_secondary=sum((self.root/'branches'/f"{c['episode']}_step{cut:04d}"/'POLICIES.json').exists()
                for c,cut in secondary_eligible)
            primary_done=(done_base==len(self.cases) and n_primary==len(eligible))
            payload=dict(version=VERSION,worker=1,smoke=bool(self.a.smoke),
                planned_episodes=len(self.cases),baseline_files=done_base,
                eligible_primary_cut40=len(eligible),paired_primary_cut40=n_primary,
                completed_secondary_cuts=n_secondary,eligible_secondary_cuts=len(secondary_eligible),
                planned_secondary_cuts=0 if self.a.smoke else 2*self.a.extra_cuts,
                completed_checkpoints=done_cuts,counts=dict(counts),
                budget_elapsed_seconds=round(time.monotonic()-self.start,2),
                stopped=bool(self.stop),all_baselines_finished=done_base==len(self.cases),
                primary_experiment_complete=primary_done,
                secondary_experiment_complete=(self.a.smoke or n_secondary==len(secondary_eligible)))
            v18.dump(self.root/'RUN_STATE.json',payload)
            if primary_done and payload['secondary_experiment_complete']:
                v18.dump(self.root/'FINAL.json',payload)
            print('V19_WORKER_END',json.dumps(payload),flush=True)
        if self.a.smoke:
            if not (self.root/'FINAL.json').exists() or done_cuts<1:
                raise RuntimeError('V19_SMOKE_NOT_FULLY_COMPLETED')


def preflight(a):
    integ.selftest()
    p=plan(a.new_per_task,a.new_init_first,a.stress_mm,a.include_dev)
    assert len([z for z in p['cases'] if z['cohort']=='new_prospective'])==10*a.new_per_task
    assert all(z['worker']==1 for z in p['cases'])
    assert all(z['init']>=40 for z in p['cases'] if z['cohort']=='new_prospective')
    if not v18.old.V13.exists() or v18.sha(v18.old.V13)!=v18.old.V13_SHA:
        raise RuntimeError('PINNED_V13_SOURCE_MISSING_OR_MODIFIED')
    if not (OUT/'V16_FROZEN_RISK.json').is_file():raise RuntimeError('V16_RISK_FILE_MISSING')
    print('V19_INTEGRAL_PREFLIGHT_OK',json.dumps(dict(physical_gpu=1,n_new_cases=10*a.new_per_task,
      primary_cut=40,secondary_cut_cases=a.extra_cuts,cuda_visible='1',
      finite_physics_gate='STRICT',same_canonical_baseline='NOOP_REPLAY_TWICE',
      frozen_predictors=True,source='V16',v18_overwrite=False)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('selftest','preflight','run'))
    p.add_argument('--worker',type=int,choices=(1,),default=1)
    p.add_argument('--hours',type=float,default=8.)
    p.add_argument('--new-per-task',type=int,default=2)
    p.add_argument('--new-init-first',type=int,default=40)
    p.add_argument('--stress-mm',type=float,default=15.)
    p.add_argument('--no-dev',dest='include_dev',action='store_false')
    p.add_argument('--replay-attempts',type=int,default=3)
    p.add_argument('--max-episodes',type=int,default=0)
    p.add_argument('--extra-cuts',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.command=='selftest':integ.selftest();print('V19_WORKER_SELFTEST_OK');return
    if a.command=='preflight':preflight(a);return
    preflight(a)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise RuntimeError('PHYSICAL_GPU1_ONLY_CUDA_VISIBLE_DEVICES_MUST_EQUAL_1')
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('CUDA_VISIBLE_DEVICE_COUNT_MUST_EQUAL_ONE')
    if not 0<=a.extra_cuts<=10*a.new_per_task:raise RuntimeError('EXTRA_CUTS_INVALID')
    Engine(a).run()

if __name__=='__main__':main()
