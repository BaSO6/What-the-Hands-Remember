from base import *
from functools import lru_cache
refs=['NOOP','BCEz','GRU1z','GRU8z','InnerBest']
grid=[0.,.05,.1,.2,.4,np.inf]
def plus(e,t):return tuple(sorted(e+(int(t),)))
def run():
 start=time.perf_counter()
 pp=dict(np.load(M/'cf_scores.npz'))
 paths=[];out=[];checkpoints={};saved_folds={};evaluations=[];calib=[]
 @lru_cache(None)
 def pre(e,sd):
  ix=np.flatnonzero(np.isin(T,e));key=tags(e)
  scores=[np.zeros((len(ix),7)),pp[key+'_S'],pp[key+f'_1_{sd}'],pp[key+f'_8_{sd}']]
  Z=np.full((40,4),-1)
  Z[ix]=np.column_stack([choice(v,'z') for v in scores]);assert np.isin(Z[ix],[0,6]).all()
  return Z
 @lru_cache(None)
 def winner(e,sd):
  tr=trainix(e);train=np.array([pre(plus(e,T[i]),sd)[i] for i in tr])
  assert (train>=0).all()
  val=G[tr[:,None],train];assert val.shape==(len(tr),4)
  sel=max(range(4),key=lambda j:(val[:,j].sum(),-(val[:,j]<0).sum(),-(train[:,j]>0).sum(),-j))
  paths.append(dict(excluded=tags(e),seed=sd,winner=refs[sel],**{refs[j]:int(val[:,j].sum()) for j in range(4)}))
  return sel
 @lru_cache(None)
 def base(e,sd):
  b=pre(e,sd)
  return np.column_stack([b,b[:,winner(e,sd)]])
 @lru_cache(None)
 def context(e,ft):
  tr=trainix(e);x=features(a,tr,ft)
  x[:,np.array(e,dtype=int)]=0
  return x
 @lru_cache(None)
 def estimate(e,sd,ft,ref):
  tr=trainix(e);te=np.flatnonzero(np.isin(T,e))
  b=np.array([base(plus(e,T[i]),sd)[i,ref] for i in tr]);bt=base(e,sd)[te,ref]
  assert np.isin(b,[0,6]).all() and np.isin(bt,[0,6]).all()
  aa=np.zeros(40);aa[tr]=b>0;aa[te]=bt>0
  x=desc(np.c_[context(e,ft),aa])
  target=G[tr]-G[tr,b,None]
  assert (target[np.arange(len(tr)),b]==0).all()
  # Same design and regularization as E2 D. Baseline command added as one bit.
  X=x[tr].reshape(len(tr)*7,-1)
  gram=X.T@X;reg=np.eye(X.shape[1])*(len(X)*.01);reg[-1,-1]=0
  v=np.linalg.solve(gram+reg,X.T@target.ravel())
  s=np.full((40,7),np.nan);s[te]=x[te]@v;s[te,bt]=0.
  key=f'{tags(e)}_{sd}_{ft}_{ref}'
  checkpoints[key]=v;saved_folds[key+'_b']=b;saved_folds[key+'_teb']=bt;saved_folds[key+'_pred']=s[te]
  return s
 for sc,t,e,tr,te in folds():
  for sd in seeds:
   for ft in ['Current','History']:
    for ref,label in enumerate(refs):
     scores=estimate(e,sd,ft,ref)[te]
     b=base(e,sd)[te,ref]
     # Independent inner OOF proposals: held-out calibration task also excluded
     # from reference selection, reference cross-fitting, PCA and regression.
     val_s=np.empty((len(tr),7));vb=np.empty(len(tr),int)
     for task in np.unique(T[tr]):
      h=plus(e,task);m=T[tr]==task
      val_s[m]=estimate(h,sd,ft,ref)[tr[m]]
      vb[m]=base(h,sd)[tr[m],ref]
     cand=val_s[:,1:].argmax(1)+1;delta=val_s[np.arange(len(tr)),cand]
     stats=[]
     for tau in grid:
      new=(vb==0)&(np.round(delta,12)>tau)
      u=int(G[tr[new],cand[new]].sum())
      stats.append((u,tau))
      calib.append(dict(scope=sc,fold=t,seed=sd,features=ft,ref=label,tau=tau,n=int(new.sum()),U=u))
     tau=max(stats)[1]
     sug=scores[:,1:].argmax(1)+1
     full=np.argmax(scores,1)
     margin=scores[np.arange(len(te)),full].round(12)
     r=np.where((b>0)&(scores[np.arange(len(te)),sug].round(12)>0),sug,b)
     uncal=np.where(margin>0,full,b)
     final=np.where(margin>np.where(b==0,tau,0.),full,b)
     assert np.array_equal(r>0,b>0)
     for ver,c in [('ref',b),('rank',r),('full',final),('uncal',uncal)]:
      if ver=='ref' and ft!='Current':continue
      name='A2.ref.'+label if ver=='ref' else 'A2.'+ft+'.'+label+'.'+ver
      record(out,sc,name,sd,te,scores if ver!='ref' else np.zeros_like(scores),c,b,label,'increment' if ver!='ref' else 'reference_action')
     evaluations.append(dict(scope=sc,task=t,seed=sd,features=ft,reference=label,reference_fit=refs[winner(e,sd)] if ref==4 else label,tau=tau,inner_add_U=max(stats)[0]))
  print(sc,t,'time',round(time.perf_counter()-start,2),flush=True)
 csvout(O/'A2.csv',out);csvout(O/'A2_reference_selection.csv',paths);csvout(O/'A2_admission.csv',evaluations);csvout(O/'A2_calibration_grid.csv',calib)
 savep(M/'increment.npz',checkpoints);savep(M/'increment_crossfit.npz',saved_folds)
 write(O/'a2_cost.json',dict(seconds=time.perf_counter()-start,increment_models=len(checkpoints),ref_selections=len(paths)))
if __name__=='__main__':run()
