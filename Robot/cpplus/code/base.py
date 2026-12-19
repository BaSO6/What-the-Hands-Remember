from gru import *
import hashlib,itertools,os
I=Path('inputs');O=Path('results');M=Path('models')
a=dict(np.load(I/'inputs.npz'))
ww=read(I/'WORLD_MATRIX.json')
assert [(x['world'],x['task'],x['trigger_tick']) for x in ww]==list(zip(a['world'],a['task'],a['clock']))
T=a['task'];Y=np.array([[z['outcomes'][str(k)]['success'] for k in A] for z in ww],int)
G=(Y-Y[:,[0]])*(1+Y[:,[0]])
id40=np.arange(40);seeds=[1729,2718,3141]
assert (Y[:,0].sum(),G.max(1).sum(),(G>0).sum(),(G<0).sum())==(26,8,26,44)
def scopes():
 for sc,excluded in [('all',()),('no02',(2,))]:
  yield sc,excluded,id40[~np.isin(T,excluded)]
def tags(e):return ''.join(map(str,sorted(e))) or 'none'
def trainix(e):return id40[~np.isin(T,list(e))]
def folds():
 for sc,e,ix in scopes():
  for t in np.unique(T[ix]):
   exc=tuple(sorted(e+(int(t),)))
   tr=trainix(exc);te=ix[T[ix]==t];assert not set(T[tr])&set(T[te])
   yield sc,t,exc,tr,te
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def choice(s,menu='full',n=12):
 d=np.round(s-s[:,[0]],n)
 if menu=='z':d[:,1:6]=-np.inf
 return d.argmax(1)
def savep(p,data):np.savez_compressed(p,**data)
def record(out,sc,name,sd,ix,s,c,b,reference,kind='utility',gate=None,rank=None):
 assert s.shape==(len(ix),7) and np.isfinite(s).all() and len(set(ix))==len(ix)
 assert len(c)==len(b)==len(ix)
 assert np.isin(c,np.arange(7)).all()
 gate=s if gate is None else gate;rank=s if rank is None else rank
 for j,i in enumerate(ix):
  y0,y,yb=Y[i,0],Y[i,c[j]],Y[i,b[j]]
  action,ref=c[j],b[j]
  mode='same' if action==ref else ('start' if ref==0 else ('cancel' if action==0 else 'switch'))
  out.append(dict(scope=sc,method=name,seed=sd,world=str(a['world'][i])[-6:],task=T[i],fold=int(T[i]),reference=reference,ref=A[ref],choice=A[action],change=mode,Y0=y0,Y=y,Yb=yb,R=int(y>y0),H=int(y<y0),U=G[i,action],dY=y-yb,dU=G[i,action]-G[i,ref],regret=G[i].max()-G[i,action],active=int(action>0),kind=kind,**dict(zip(A,s[j])),**{'gate_'+k:v for k,v in zip(A,gate[j])},**{'rank_'+k:v for k,v in zip(A,rank[j])}))
