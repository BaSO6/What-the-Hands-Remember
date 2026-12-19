from base import *
import pandas as pd
def run():
 h=pd.read_csv(O/'geometry.csv')
 z=pd.read_csv(O/'gamma.csv')
 v=pd.read_csv('PER_WORLD_PREDICTIONS.csv')
 # Compare the *same* trained full-rank operator to its own 15 contrasts.
 rows=[];A0=np.eye(6);Rmat=np.array([A0[i]-A0[j] for i,j in itertools.combinations(range(6),2)])
 for sc,t,e,tr,te in folds():
  f=np.load(M/f'A3_{sc}_{t}.npz')
  for sd in seeds:
   key=f'{sc}_{t}_{sd}_Full_24_';j=f[key+'J'][:,:6,:]
   assert np.isfinite(j).all()
   rank=np.einsum('qa,cad->cqd',Rmat,j)
   for g in (0,1):
    leak=np.linalg.norm(np.einsum('ij,jk->ik',rank[g],np.eye(24)-np.einsum('ik,kj->ij',np.linalg.pinv(j[g]),j[g])))
    assert leak<1e-9
    rows.append(dict(scope=sc,fold=t,seed=sd,condition=g,gate_rank=np.linalg.matrix_rank(j[g]),tied_rank=np.linalg.matrix_rank(rank[g]),outside_norm=leak))
 csvout(O/'tied_operator.csv',rows)
 # Rankings and gated choices are evaluated separately for each group.
 records=[]
 for sc,e,ix in scopes():
  for r in [2,4,8,24]:
   box=h[(h.scope==sc)&(h['rank']==r)]
   for name,g in box.groupby('mode'):
    rec=dict(scope=sc,rank=r,model=name,params=g.nparam.mean(),MAC=g.mac.mean(),U=g.U.sum()/3,gate_MSE=g.gate_mse.mean(),rank_MSE=g.rank_mse.mean(),pair_acc=g.correct.sum()/g.pairs.sum(),gradient_cos=g.grad_cos.mean(),avg_principal_angle=g.angle.mean(),projection_grad_cos=g.W_final.mean())
    records.append(rec)
 pd.DataFrame(records).to_csv(O/'subspace_overview.csv',index=False)
 metrics=pd.read_csv(O/'SEED_MEANS.csv')
 forecast=[]
 for sc,e,ix in scopes():
  val=metrics[metrics.scope==sc].set_index('method').U
  for r in [1,2,4,8,16,24]:
   box=z[(z.scope==sc)&(z['rank']==r)]
   a0=dict(scope=sc,rank=r)
   for name,d in box.groupby('head'):
    a0[name]=d[['gamma','gamma_fraction','local0','local1']].mean().to_dict()
   if r in [2,4,8,24]:
    a0['Cond_minus_Global']=val[f'A3.r{r}.Cond']-val[f'A3.r{r}.Global']
    a0['Dual_minus_Cond']=val[f'A3.r{r}.Dual']-val[f'A3.r{r}.Cond']
   forecast.append(a0)
 sm=pd.DataFrame(records);sel=sm.replace({np.nan:None})
 write(Path('SUBSPACE_ANALYSIS.json'),dict(source='ordinary history M2 t-1. No KV.',stem='24 features, training folds only for function geometry',ranks=[2,4,8,24],conditional_matrices='separate linear condition blocks. Full head Jacobian for each condition, no cross-fold coordinate multiplication',rank_targets='15 pairwise differences',max_tied_rank_outside_gate_norm=max(x['outside_norm'] for x in rows),tied_rank_range=[int(min(x['tied_rank'] for x in rows)),int(max(x['tied_rank'] for x in rows))],sensitivity=forecast,models=sel.to_dict('records'),prediction_new_data='Rank 4 should have larger local sensitivity gap than rank 8, mainly for condition 1 in the ranking head. Test separately from policy utility. No protocol forecast possible.'))
 costs={f:read(O/(f+'.json')) for f in ['crossfit','a1_cost','a2_cost','a3_cost']}
 write(Path('KV_IDENTITY_AUDIT.json'),dict(status='BLOCKED_BEFORE_MODEL_LOAD',old_world_inputs=320,real_model_replays=0,valid_native_KV=0,inputs_verified_only=True,remote={'huawei-current':'name resolution failed','zenith':'SSH connection not permitted by execution environment'},local=read(I/'local_preflight.json'),hook_interface_only='synthetic unit test passed, not native evidence',target_layers_zero_based=[15,23],requires='match exact model, prompt/visual layout, per-attention vs returned cache, logits, consumed tokens, duplicate capture, off/on raw and decoded actions; online non-interference separately',cost_plan={'targets':320,'off_on_repeat':960},labels='None of the current 40 worlds has a validated KV feature in this study.'))
 write(Path('CLOSED_LOOP_RESULTS.json'),dict(fresh_worlds=0,actual_new_policy_calls=0,actual_new_physical_steps=0,n_confirmed_worlds=0,new_success_rate=None,R=None,H=None,U=None,reason='no matched active GPU session',old_trace_dispatch=read(O/'G1_dispatch.json'),old_prefix=read(O/'G1_prefix.json'),frozen=read(Path('gpu/frozen/plan.json')),old_replay_only={'NOOP':26,'GRU8_1729':32,'Current_BCE_increment':31,'denominator':40},unseen_task_family_verified=False))
 write(Path('MECHANISM_INTERVENTION_RESULTS.json'),dict(phase_F='NOT_RUN_REQUIRES_VALID_KV',real_kv_interventions=0,ordinary_history_this_round='Frozen-basis re-read, no native cache intervention.',self_cross=[k for k in sel.to_dict('records') if k['model'] in ['SelfRead','CrossRead']],previous_ordinary_only={'full_D_r4_U':-9,'remove_cond_U':-16/3,'remove_random_U':-8.0625,'restore_U':-9,'source':'DEV31_Next_Repro.zip, not new data'},conclusion='No stable evidence for necessary separation on these task folds.'))
 dd=pd.read_csv(I/'old_distances.csv')
 assert dd.permutation_p_two_sided.count()==204 and dd.permutation_p_two_sided.min()>.05
 frames=[json.loads(l) for l in (I/'input_hashes.jsonl').read_text().splitlines()]
 assert len(frames)==320 and len(set((q['world'],q['tick']) for q in frames))==320
 pair=pd.read_csv(I/'pairs.csv')
 assert pair.exact.sum()==0 and (pair.joint_best==0).sum()==1 and pair.query('chosen==1 and joint_best==0').empty
 write(Path('EXPERIMENT_REGISTRY.json'),dict(version='DEV31-CP-KVM-plus-20261212',status='CPU_COMPLETE_GPU_BLOCKED',unit='world',n=40,tasks=10,scopes=['all','no02 retrained'],distances_audited=204,prior=read(I/'sources.json'),handoff='Archive located by title and size 11790908; DNS prevented byte verification. Runbook inside E1 archive verified separately.',seeds=seeds,split='outer leave one task out. A2 task-level nested cross-fitting includes reference selection and threshold estimation.',preexisting='E1 + earlier E2 OOF scores + frozen ordinary M2. All labels remain DEV only.',costs=costs,verification=read(O/'verification.json'),independent_numeric=read(O/'numeric.json'),costs_note='single recorded CPU pass for each training script, not including checks, independent reruns, plotting, and historical E1 runs',arms={'A1':'completed, projection predictions crossed at fixed gate','A2':'completed, no test-specific threshold','A3':'completed on ordinary GRU only','A4':'completed, new incremental vs saved S/W/D/J','B':'blocked, tests of interfaces only','C':'requires native tensors','D':'ordinary analog, single protocol','E':'existing matching audited, no constructed trial','F':'not eligible','G':'old dispatch only; no new world','H':'not reached'},frozen=read(M/'BCE_increment_DEV.json'),old_acceptance_modified=False,sealed_worlds_opened=0))
 # Planning illustration using observed discordance, not an observed new effect.
 # Paired difference: Var(D)=p(discordance)-delta^2. Design effects are sensitivity assumptions.
 rows=[]
 for q in [.125,.175,.25]:
  for delta in [.05,.1]:
   for rho in [0,.1,.2]:
    var=q-delta**2;N=(1.959964+.841621)**2*var/delta**2
    tasks=int(np.ceil(N*(1+3*rho)/4))
    rows.append(dict(discordance=q,target=delta,assumed_icc=rho,worlds_per_task=4,tasks=tasks,worlds=4*tasks))
 csvout(O/'power_scenarios.csv',rows)
if __name__=='__main__':run()
