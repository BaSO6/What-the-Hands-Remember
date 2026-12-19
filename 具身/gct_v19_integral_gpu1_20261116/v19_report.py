#!/usr/bin/env python3
"""V19 deterministic post-hoc report. Read test labels only here, never during trigger selection."""
import argparse,csv,json,pathlib,hashlib,math
from v19_integral import FrozenIntegral
from collections import defaultdict
import numpy as np
DEFAULT=pathlib.Path('/home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_v19_integral_gpu1_20261116')
ARM_NAMES=['geometry_stage','bounded_geometry']
METRICS=['integral_joint','recent5_joint','persistent_entropy','physical_weighted','risk_area','ewma10_joint','H_integral','H_recent5','v16_action_policy_risk']
RULES=['integral_joint','recent5_joint','persistent_entropy','v16_action_policy']

def auc(y,s):
    y=np.asarray(y,int);s=np.asarray(s,float);pos=s[y==1];neg=s[y==0]
    if not len(pos) or not len(neg):return float('nan')
    return float((sum(np.sum(p>neg)+.5*np.sum(p==neg) for p in pos))/(len(pos)*len(neg)))

def ap(y,s):
    y=np.asarray(y,int);s=np.asarray(s,float)
    if y.sum()==0:return float('nan')
    out=0.;start=0
    for z in np.unique(s)[::-1]:
        taken=s>=z; prior=s>z
        n=int(np.sum(y[taken]))-int(np.sum(y[prior]));
        if n:out+=(n/y.sum())*(np.sum(y[taken])/np.sum(taken))
    return float(out)

def bootstrap_task_auc(rows,k,n_boot=1500):
    if not rows:return [float('nan')]*2
    tasks=sorted(set(r['task'] for r in rows));rng=np.random.RandomState(260116)
    dist=[]
    for _ in range(n_boot):
        batch=[r for t in rng.choice(tasks,size=len(tasks),replace=True) for r in rows if r['task']==t]
        v=auc([r['failure'] for r in batch],[r[k] for r in batch]);
        if np.isfinite(v):dist.append(v)
    return [float(x) for x in np.quantile(dist,[.025,.975])] if len(dist)>20 else [float('nan')]*2

def write_csv(p,rows):
    if not rows:return
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row.keys()))
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def read(p):return json.loads(p.read_text())

def report(out):
    root=out/'data/worker1';dst=out/'reports';dst.mkdir(parents=True,exist_ok=True)
    risk_rows=[];baseline=[];pairs=[];timeline=[];policy_records=[];errors=[];post_deltas=[]
    frozen=FrozenIntegral(out if (out/'FROZEN_JOINT_INTEGRAL.json').exists() else pathlib.Path(__file__).parent)
    baseline_full={}
    for p in sorted((root/'baseline').glob('*.json')):
        b=read(p);baseline_full[b['episode']]=b;baseline.append(dict(episode=b['episode'],task=b['task'],cohort=b.get('cohort','new'),
            init=b['init'],success=int(b['success']),failure=1-int(b['success']),steps=b['steps'],
            stress_m=b.get('stress_m',0)))
        rp=root/'risk'/p.name
        if not rp.exists():continue
        for cut,score in read(rp)['scores'].items():
            rec=dict(episode=b['episode'],task=b['task'],success=int(b['success']),failure=1-int(b['success']),
               stress_m=b.get('stress_m',0),cut=int(cut),baseline_steps=b['steps'])
            for k in METRICS:
                if k in score:rec[k]=score[k]
            rec.update({f'alert_{k}':int(score['alerts'][k]) for k in RULES if k in score['alerts']})
            risk_rows.append(rec)
    for folder in sorted((root/'branches').glob('*')):
        if not folder.is_dir():continue
        pp=folder/'POLICIES.json';no=folder/'NOOP_GATE.json'
        if not pp.exists() or not no.exists():continue
        d=read(pp);noop=read(no);arms={name:read(folder/(name+'.json')) for name in ARM_NAMES}
        episode=noop['episode'];task=noop['task'];cut=int(noop['cut'])
        r=dict(episode=episode,task=task,cut=cut,stress_m=noop.get('stress_m',0),
            original_success=int(d['original_cached_success']),noop_success=int(noop['success']),
            canonical_shift=int(noop['success']!=d['original_cached_success']),
            noop_steps=noop['remaining_steps'])
        for arm,arc in arms.items():
            pairs.append(dict(r,arm=arm,intervened_success=int(arc['success']),
                rescue=int(not noop['success'] and arc['success']),
                harm=int(noop['success'] and not arc['success']),
                delta_success=arc['delta_success'],
                first_action_delta=arc['first_action_diff_from_canonical_noop'],
                first_progress_delta_m=arc['first_step_progress_delta_m'],
                modified_steps=arc['action_modified_steps'],
                remaining_steps=arc['remaining_steps']))
        scores=d['score'];
        if cut==40:
            policy_records.append(dict(r,**{k:float(scores[k]) for k in METRICS if k in scores},
                **{f'alert_{k}':int(scores['alerts'][k]) for k in RULES if k in scores['alerts']},
                **{f'success_{arm}':int(arms[arm]['success']) for arm in ARM_NAMES}))
        for arm,arc in [('noop',noop),*arms.items()]:
            origin_eef=noop['rows'][0]['eef_target_distance_m'] if noop['rows'] else None
            for j,step in enumerate(arc['rows'][:100]):
                timeline.append(dict(episode=episode,task=task,cut=cut,arm=arm,dt=j+1,
                     action_change_l2=step['change_l2'],mean_entropy=step['mean_entropy'],
                     sum_logp=step['sum_logp'],min_bin_gap=step['min_bin_gap'],
                     gripper_action=step['gripper_action'],
                     eef_target_dist_m=step['eef_target_distance_m'],
                     target_goal_dist_m=step['target_goal_distance_m'],
                     eef_move_m=step['eef_move_m'],
                     stage_progress_m=step['stage_progress_m']))
        # For the same physics checkpoint, compare the entire suffix, not only first action.
        for arm,arc in arms.items():
            for horizon in (5,10,20,40):
                if min(len(noop['rows']),len(arc['rows']))<horizon:continue
                n=noop['rows'][:horizon];v=arc['rows'][:horizon]
                delta=dict(episode=episode,task=task,cut=cut,arm=arm,horizon=horizon,
                    final_success=int(arc['success']),noop_success=int(noop['success']),
                    delta_mean_entropy=float(np.mean([r['mean_entropy'] for r in v])-np.mean([r['mean_entropy'] for r in n])),
                    delta_integrated_eef_distance_m=float(np.mean([r['eef_target_distance_m'] for r in v])-np.mean([r['eef_target_distance_m'] for r in n])),
                    delta_integrated_goal_distance_m=float(np.mean([r['target_goal_distance_m'] for r in v])-np.mean([r['target_goal_distance_m'] for r in n])),
                    delta_last_eef_distance_m=float(v[-1]['eef_target_distance_m']-n[-1]['eef_target_distance_m']),
                    delta_last_goal_distance_m=float(v[-1]['target_goal_distance_m']-n[-1]['target_goal_distance_m']))
                if cut+horizon<=60 and episode in baseline_full:
                    prefix=baseline_full[episode]['rows'][:cut]
                    no_score=frozen.scoring(prefix+n,task,cut+horizon)
                    arm_score=frozen.scoring(prefix+v,task,cut+horizon)
                    delta['delta_joint_integral_risk']=float(arm_score['integral_joint']-no_score['integral_joint'])
                    delta['delta_persistent_entropy_integral']=float(arm_score['persistent_entropy']-no_score['persistent_entropy'])
                post_deltas.append(delta)
    for p in sorted((root/'errors').glob('*.json')):
        z=read(p);errors.append(dict(file=p.name,error=z.get('error','')))
    for p in sorted((root/'replay_diagnostics').glob('*.json')):
        errors.append(dict(file=p.name,error='PHYSICAL_REPLAY_DIAGNOSTIC'))
    for p in sorted((root/'branches').glob('*/NOOP_REPRODUCIBILITY_ERROR.json')):
        errors.append(dict(file=str(p.relative_to(root)),error='NOOP_NOT_REPRODUCIBLE'))
    write_csv(dst/'BASELINE.csv',baseline)
    write_csv(dst/'FROZEN_RISK_SCORES.csv',risk_rows)
    write_csv(dst/'PAIRED_CHECKPOINT_OUTCOMES.csv',pairs)
    write_csv(dst/'POST_INTERVENTION_100STEP.csv',timeline)
    write_csv(dst/'POST_INTERVENTION_DELTAS.csv',post_deltas)
    write_csv(dst/'ERRORS.csv',errors)
    ytable=[]
    for cut in (5,10,20,40,60):
        bb=[r for r in risk_rows if r['cut']==cut]
        for key in METRICS:
            subset=[r for r in bb if key in r]
            y=[r['failure'] for r in subset];s=[r[key] for r in subset]
            ci=bootstrap_task_auc(subset,key) if cut in (20,40,60) else [float('nan')]*2
            if not subset:continue
            ytable.append(dict(cut=cut,method=key,episodes=len(subset),failures=sum(y),
                  AUROC=auc(y,s),AUPRC=ap(y,s),CI_task_lo=ci[0],CI_task_hi=ci[1],
                  note='V19 holdout predictions: V16 frozen, no V19 fitting'))
    write_csv(dst/'PREDICTION_METRICS.csv',ytable)
    # Potential outcomes are both actually simulated. Distinct scoring rules
    # select the same intervention without causing extra physical simulation.
    policy=[]
    for arm in ARM_NAMES:
        matched=[r for r in policy_records if f'success_{arm}' in r]
        for method in ('never','always',*RULES,'random_hash_10pct'):
            if method in RULES and any('alert_'+method not in r for r in matched):continue
            successes=[];used=0;rescue=0;harm=0
            for r in matched:
                if method=='never':apply=False
                elif method=='always':apply=True
                elif method=='random_hash_10pct':
                    apply=(int(hashlib.sha256(f'V19:{r["episode"]}'.encode()).hexdigest()[:8],16)%10==0)
                else:apply=bool(r['alert_'+method])
                used+=int(apply)
                s=int(r[f'success_{arm}']) if apply else int(r['noop_success'])
                successes.append(s)
                if apply and s and not r['noop_success']:rescue+=1
                if apply and not s and r['noop_success']:harm+=1
            policy.append(dict(arm=arm,rule=method,n_complete_pairs=len(matched),
                  interventions=used,successes=sum(successes),success_rate=sum(successes)/len(matched) if matched else None,
                  rescues=rescue,harms=harm,net_vs_noop=rescue-harm,
                  note='one prespecified cut40 per new episode; same full simulated potential outcomes'))
        # Post-hoc fixed budget ranking: use scores only to choose top k,
        # choose k from an outcome-independent budget not from observed failures.
        for k in (2,4,6):
            for method in RULES:
                if any(method not in r for r in matched):continue
                rank=sorted(matched,key=lambda r:(-r[method],r['episode']))
                selected={r['episode'] for r in rank[:k]}
                yp=[r[f'success_{arm}'] if r['episode'] in selected else r['noop_success'] for r in matched]
                policy.append(dict(arm=arm,rule=f'top{k}_{method}_retrospective_budget',n_complete_pairs=len(matched),
                    interventions=min(k,len(matched)),successes=sum(yp),success_rate=sum(yp)/len(yp) if yp else None,
                    rescues=sum(r['episode'] in selected and r['success_'+arm] and not r['noop_success'] for r in matched),
                    harms=sum(r['episode'] in selected and not r['success_'+arm] and r['noop_success'] for r in matched),
                    net_vs_noop=sum(yp)-sum(r['noop_success'] for r in matched),
                    note='NOT deployable threshold: retrospective rank across full cohort; outcomes not used for ranking'))
    write_csv(dst/'POLICY_COMPARISON.csv',policy)
    summary=dict(version='v19-integrated-risk-prospective-gpu1-v1',
       baselines=len(baseline),failures=sum(r['failure'] for r in baseline),
       cuts_with_scores=len(risk_rows),fully_paired_checkpoints=len({(r['episode'],r['cut']) for r in pairs}),
       primary_cut_pairs=len(policy_records),primary_cut_episode_unique=len(set(r['episode'] for r in policy_records)),
       replay_diagnostics=sum('PHYSICAL_REPLAY' in r['error'] for r in errors),
       errors=len(errors),prediction_metrics=ytable,intervention_policies=policy,
       future_lookahead_not_used=True,risk_fit_dataset='V16_only',
       original_vs_canonical_outcome_disagreements=sum(r['canonical_shift'] for r in policy_records),
       caveat='Small number of independent failures; successful intervened branch does not prove risk integral caused repair')
    def clean(obj):
        if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
        if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
        if isinstance(obj,(float,np.floating)) and not np.isfinite(obj):return None
        return obj
    (dst/'SUMMARY.json').write_text(json.dumps(clean(summary),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    md=['# V19 积分预警与物理干预审计（GPU1）','',
        f"原始独立基线：**{len(baseline)}**（失败 {summary['failures']}）；完整配对检查点 **{summary['fully_paired_checkpoints']}**；第40步用于政策比较 **{len(policy_records)}**；错误/诊断 **{len(errors)}**。",'',
        '预测器与阈值冻结于 V16，V19 测试标签没有参与拟合。','',
        '## 第40步预警能力','', '|评分|AUROC|AUPRC|n|失败|','|---|---:|---:|---:|---:|']
    for r in ytable:
        if r['cut']==40:md.append(f"|{r['method']}|{r['AUROC']:.3f}|{r['AUPRC']:.3f}|{r['episodes']}|{r['failures']}|")
    md.extend(['','## 第40步同检查点策略比较','','|修正|触发器|干预次数|救援|误伤|净收益|','|---|---|---:|---:|---:|---:|'])
    for r in policy:
        if '_retrospective_' not in r['rule']:
            md.append(f"|{r['arm']}|{r['rule']}|{r['interventions']}|{r['rescues']}|{r['harms']}|{r['net_vs_noop']}|")
    md.extend(['','## 预先设定的假设与可否证条件','','H1：联合积分风险第40步 AUROC 高于最近5步；失败数少时只报告差值及区间，不强行宣称显著。',
        'H2：积分触发器在相同动作与相同切点下比最近5步触发器有更高的净救援收益；必须同时报告触发次数和预算匹配排名。',
        'H3：物理不利进度积分具有额外预测信息；其阈值未在 V16 校准，不拿 V19 标签调阈值。',
        'H4：修正后 5–20 步的风险与物理距离确实改变；只有配对物理干预才能评估因果影响。',
        '注意：第40步以后的干预轨迹保存了逐步七维动作、策略指标和物理距离；前40步来自原始基线，均可复算。',
        '原始 on-policy 成败与 canonical no-op 成败不同的轨迹不得混作同一潜在结果。',
        '发生完整回放门禁失败的检查点不能归入方法失效。','','详见 SUMMARY.json 与各 CSV。'])
    (dst/'REPORT_ZH.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print('V19_REPORT_COMPLETE',str(dst),json.dumps({k:summary[k] for k in ('baselines','failures','fully_paired_checkpoints','primary_cut_pairs','errors')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=DEFAULT)
    a=p.parse_args();report(a.out)
