from base import *
import pandas as pd
from collections import defaultdict
def run():
 path=Path('gpu').resolve();sys.path.insert(0,str(path))
 from propose import Increment
 frozen=Increment(M)
 x=features(a,id40,'Current');b=choice(expit(desc(x)@frozen.w['Current_S']),'z')
 d=desc(np.c_[x,b>0])@frozen.w['beta'];d[id40,b]=0
 md=0;tick=[]
 for i in id40:
  args=T[i],a['clock'][i],a['proprio'][i,-1],a['action'][i,-1]
  s=frozen.score(*args);assert s['reference']==A[b[i]]
  md=max(md,float(np.max(abs(d[i]-s['delta']))))
  for _ in range(5):
   start=time.perf_counter_ns();frozen.score(*args);tick.append((time.perf_counter_ns()-start)/1.e6)
 assert md<1e-7
 folds0=read(M/'splits.json')
 for rec in folds0:
  exc=[int(v) for v in rec['excluded']]
  tr=rec['train_ids'];te=rec['predicted_ids']
  assert set(T[tr]).isdisjoint(T[te]) and set(T[te])==set(exc) and sorted(tr+te)==list(range(40))
 # Reconstruct A2 reference labels from the correctly nested fits and chosen training-only policy.
 z=dict(np.load(M/'increment_crossfit.npz'));cf=dict(np.load(M/'cf_scores.npz'))
 selection={(r.excluded,r.seed):r.winner for r in pd.read_csv(O/'A2_reference_selection.csv',dtype={'excluded':str}).itertuples()}
 n=0
 for k,b0 in z.items():
  if not k.endswith('_b'):continue
  ex,sd,ft,ref,_=k.split('_');tr=trainix([int(v) for v in ex])
  for i,target in zip(tr,b0):
   h=''.join(sorted(ex+str(T[i])));allhel=np.flatnonzero(np.isin(T,[int(v) for v in h]))
   refcode=['NOOP','BCEz','GRU1z','GRU8z','InnerBest'][int(ref)]
   if refcode=='InnerBest':refcode=selection[(h,int(sd))]
   if refcode=='NOOP':expected=0
   else:
    suff='S' if refcode=='BCEz' else refcode[3]+'_'+sd
    vv=cf[h+'_'+suff][np.where(allhel==i)[0][0]]
    expected=6 if np.round(vv[6]-vv[0],12)>0 else 0
   assert target==expected;n+=1
 orig=read(I/'costs.json');obs=pd.read_csv('PER_WORLD_PREDICTIONS.csv',float_precision='round_trip')
 N=0;maxerr=0.;maxjac=0.;jacn=0;F=dict(np.load(I/'frozen.npz'));gcheck=0
 for sc,t,exc,tr,te in folds():
  P=dict(np.load(M/f'A3_{sc}_{t}.npz'))
  assert all(np.isfinite(v).all() for v in P.values())
  for sd in seeds:
   tag=f'{sc}_{t}_{sd}';mem=F[tag+'_x'].astype(float)
   x=mem-mem[tr].mean(0);x=x/np.sqrt(np.mean(x[tr]**2))
   c=F[tag+'_current'].astype(float)
   g=(abs(a['proprio'][:,-1,-2]-a['proprio'][:,-1,-1])>P[tag+'_cut']).astype(int)
   assert not c[te,24:34].any()
   R=obs[(obs.scope==sc)&(obs.task==t)&(obs.seed==sd)&obs.method.str.startswith('A3.')].sort_values('world')
   for name,rr in R.groupby('method'):
    _,rank,mode=name.split('.');r=int(rank[1:])
    f=tag+f'_{mode}_{r}_'
    q1=P.get(f+'Q0');q2=P.get(f+'Q1',q1)
    def readout(v,k,mode=mode):
     arr=v.copy()
     if k is not None:
      for jj,i in enumerate(te):
       W=k if k.ndim==2 else k[g[i]];b=v[jj]@W;b=np.tanh(b) if mode=='Adapter' else b
       arr[jj]=b@W.T
     return np.c_[c[te],g[te],arr*(1-g[te,None]),arr*g[te,None]]
    y=readout(x[te],q1)@P[f+'mW'].T+P[f+'mb']
    rankout=readout(x[te],q2)@P[f+'nW'].T+P[f+'nb']
    maxerr=max(maxerr,abs(y-rr[['gate_'+k for k in A[1:]]].to_numpy()).max(),abs(rankout-rr[['rank_'+k for k in A[1:]]].to_numpy()).max())
    choice_test=np.where(y.max(1).round(10)>0,rankout.round(10).argmax(1)+1,0)
    assert np.array_equal(rr.choice,A[choice_test]);N+=len(rr)
    if mode=='Full':
     J=P[f+'J']
     for gi in [0,1]:
      sl=slice(36+gi*24,60+gi*24);gate=P[f+'mW'][:,sl];rank=P[f+'nW'][:,sl];l,rj=np.triu_indices(6,k=1)
      analytic=np.r_[gate,rank[l]-rank[rj]];maxjac=max(maxjac,abs(analytic-J[gi]).max());jacn+=1
 assert maxerr<1e-8 and maxjac<1e-10
 assert len(orig)==40 and len(folds0)==511
 write(O/'verification.json',dict(all_oof_rows=len(obs),split_hash=digest(M/'splits.json'),nested_splits=len(folds0),reference_training_decisions_checked=n,A3_decisions_numpy=N,A3_max_error=maxerr,full_jacobians=jacn,full_jacobian_max_difference=maxjac,deploy_delta_max_error=md,supplemental_CPU_ms_p50_p95=np.percentile(tick,[50,95]),old_trajectory_calls=sum(i['policy_calls_total'] for i in orig),new_VLA_calls=0))
 print(read(O/'verification.json'))
if __name__=='__main__':run()
