from base import *
from a2 import grid
import pandas as pd
def run():
 w=dict(np.load('gpu/frozen/deploy.npz'));raw=np.c_[a['proprio'][:,-1],a['action'][:,-1]]
 x=features(a,id40,'Current')
 def calculate(v):
  y=desc(v);X=y.reshape(len(v)*7,-1)
  regular=np.eye(X.shape[1])*(len(X)*.01);regular[-1,-1]=0
  return X,regular
 zz=np.c_[np.eye(10)[T],(a['clock']-w['clock'][0])/w['clock'][1],(raw-w['Current_mu'])@w['Current_proj']]
 assert np.max(abs(x-zz))<1e-7
 cf=dict(np.load(I/'linear.npz'));v=cf['all|task|Current|S'];b=choice(v,'z')
 target=G-G[id40,b,None];X,reg=calculate(np.c_[x,b>0])
 beta=np.linalg.solve(X.T@X+reg,X.T@target.ravel())
 tab=pd.read_csv(O/'A2.csv',float_precision='round_trip')
 d=tab[(tab.scope=='all')&(tab.method=='A2.Current.BCEz.uncal')&(tab.seed==1729)].sort_values('world')
 assert np.array_equal(d.ref,A[b])
 inc=d[list(A)].to_numpy()
 op=1+inc[:,1:].argmax(1);u=inc[id40,op].round(12)
 val=[(int(G[(b==0)&(u>tau),op[(b==0)&(u>tau)]].sum()),tau) for tau in grid]
 threshold=max(val)[1]
 keep=['clock','Current_mu','Current_proj','Current_S']
 state={k:w[k] for k in keep};state.update(beta=beta,threshold=threshold)
 file=M/'BCE_increment_DEV.npz';savep(file,state)
 write(M/'BCE_increment_DEV.json',dict(status='FROZEN_NEW_DEV_CANDIDATE_ONLY',sha256=digest(file),train='40 DEV. OOF reference for training, original full refit for inference.',reference_sha=digest('gpu/frozen/deploy.npz'),add_rule='never' if np.isinf(threshold) else str(threshold),validation='None. Does not change the previous G1 list.',calibration=[dict(threshold=str(v),add_U=q) for q,v in val]))
if __name__=='__main__':run()
