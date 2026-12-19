"""Replicate A2 predictions and ridge fit with explicit contractions, independent
of the sign convention of eig/Gram. No use of external test labels here."""
from base import *
import pandas as pd
def alt(tr,e,ft):
 n=40;w=np.full(len(tr),1/len(tr));tc=np.eye(10)[T]
 if e:tc[:,list(e)]=0
 def std(x):
  c=x[tr].mean(0);v=x[tr].std(0)
  return np.where(v>1e-7,(x-c)/np.maximum(1e-7,v),0)
 def block(z):
  m=std(z.reshape(n,-1));return m/np.sqrt(max(1,(m[tr]**2).sum(1).mean()))
 obs=np.concatenate([a['proprio'],a['action']],2)
 B=block(obs[:,-1])
 if ft=='History':B=np.c_[B,block(obs[:,:-1]-obs[:,[-1]])]
 vals,V=np.linalg.eigh(np.einsum('id,jd->ij',B[tr],B[tr])/len(tr))
 ix=np.where(vals>1.e-10)[0][-8:][::-1]
 proj=np.einsum('id,ir->dr',B[tr],V[:,ix])/np.sqrt(len(tr)*vals[ix])
 return np.c_[tc,std(a['clock'][:,None].astype(float)),std(np.einsum('ij,jr->ir',B,proj))]
def run():
 z=dict(np.load(M/'increment_crossfit.npz'));mx=0;nc=0;stash={};cnt=0
 for key in z:
  if not key.endswith('_b'):continue
  tag=key[:-2];ex,sd,ft,ref=tag.split('_')
  e=tuple(int(i) for i in ex);tr=trainix(e);te=np.setdiff1d(id40,tr)
  if (e,ft) not in stash:stash[e,ft]=alt(tr,e,ft)
  x=stash[e,ft];b=z[key];g=z[tag+'_teb'];X=desc(np.c_[x[tr],b>0]);X=X.reshape(-1,X.shape[-1])
  target=(G[tr]-G[tr,b,None]).flatten();reg=np.eye(X.shape[1])*(len(X)*.01);reg[-1,-1]=0
  v=np.linalg.solve(np.einsum('ij,ik->jk',X,X)+reg,np.einsum('ij,i->j',X,target))
  pred=np.einsum('ikj,j->ik',desc(np.c_[x[te],g>0]),v);pred[np.arange(len(g)),g]=0.
  orig=z[tag+'_pred']
  assert np.isfinite(pred).all() and np.isfinite(orig).all()
  mx=max(mx,float(abs(orig-pred).max()));nc+=int((np.argmax(orig,1)!=np.argmax(pred,1)).sum());cnt+=1
 assert mx<1.e-7 and nc==0
 full=alt(id40,(),'Current');p=dict(np.load(M/'BCE_increment_DEV.npz'))
 raw=np.c_[a['proprio'][:,-1],a['action'][:,-1]]
 latent=np.einsum('id,dr->ir',raw-p['Current_mu'],p['Current_proj'])
 err=float(np.max(abs(np.abs(full[:,11:])-np.abs(latent))))
 assert err<1e-7
 write(O/'numeric.json',dict(fits=cnt,inc_max_error=mx,changed_argmax=nc,current_eigenfeatures_abs_max_error=err))
 print(read(O/'numeric.json'))
if __name__=='__main__':run()
