from pathlib import Path
import json,csv,time,sys,itertools,hashlib
import numpy as np,torch
from torch import nn
from prepare import rows
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
RANK=[1,2,4,8,16,24];SEEDS=[1729,2718,3141]
A=np.array(['NOOP','X_POS','X_NEG','Y_POS','Y_NEG','Z_POS','Z_NEG'])
def dump(p,z):
    Path(p).write_text(json.dumps(z,ensure_ascii=False,indent=2,default=lambda v:v.tolist()))
def get():
    a=dict(np.load('input/inputs.npz',allow_pickle=False))
    W=json.loads(Path('input/WORLD_MATRIX.json').read_text())
    assert list(a['world'])==[w['world'] for w in W]
    a['key']=np.array([w['world'][-6:] for w in W])
    Y=np.array([[w['outcomes'][d]['success'] for d in A] for w in W])
    assert (Y[:,0]==[w['y0'] for w in W]).all()
    return a,Y,(1+Y[:,[0]])*(Y-Y[:,[0]])
def folds(a):
    for sc in ['all','no02']:
        k=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        for task in np.unique(a['task'][k]):
            tr=k[a['task'][k]!=task];te=k[a['task'][k]==task]
            assert not set(a['task'][tr])&set(a['task'][te]) and len(te)==4
            for seed in SEEDS:yield sc,task,seed,tr,te
def orderpair(g,s):
    i,j=np.triu_indices(6,1);a=g[:,1:][:,i]-g[:,1:][:,j];b=s[:,1:][:,i]-s[:,1:][:,j]
    ok=a!=0
    return (((a*b>0)+.5*(b==0))*ok).sum(1),ok.sum(1)
def actions(v,menu):
    d=np.round(v-v[:,[0]],10)
    if menu=='z':d[:,1:6]=-np.inf
    return d.argmax(1)
def metric(Y,U,S,menu):
    assert S.shape==Y.shape==U.shape and np.isfinite(S).all()
    action=actions(S,menu);q=Y[np.arange(len(Y)),action];z=Y[:,0]
    h=int((z>q).sum());r=int((z<q).sum())
    best=U.max(1) if menu=='full' else U[:,[0,6]].max(1)
    right,tot=orderpair(U,S)
    return dict(n=len(q),base=int(z.sum()),success=int(q.sum()),rate=float(q.mean()),R=r,H=h,delta=r-h,U=r-2*h,act=int((action!=0).sum()),regret=int(best.sum()-r+2*h),pair_acc=float(right.sum()/tot.sum()) if tot.sum()>0 else None,pair_macro=float((right[tot>0]/tot[tot>0]).mean()) if tot.sum() else None,pair_worlds=int(sum(tot>0)),strict_pairs=int(tot.sum()))
def report(a,Y,U,S,ix,meta,detailed=True):
    res=[];obs=[]
    for menu in ['full','z']:
        args=dict(**meta,menu=menu);r=metric(Y[ix],U[ix],S,menu)
        res.append(dict(**args,**r))
        if not detailed:continue
        act=actions(S,menu)
        for i,j in enumerate(ix):
            y0=Y[j,0];e=Y[j,act[i]]
            obs.append(dict(**args,world=a['key'][j],task=a['task'][j],choice=A[act[i]],base=y0,success=e,R=int(e>y0),H=int(e<y0),U=U[j,act[i]],regret=(U[j].max() if menu=='full' else U[j,[0,6]].max())-U[j,act[i]],**dict(zip(A,S[i]))))
    return res,obs
def framepc(K,idx,npc=8):
    T=K[np.ix_(idx,idx)];center=T.mean(0);overall=T.mean()
    H=T-center[None,:]-center[:,None]+overall
    val,vec=np.linalg.eigh(H)
    select=np.arange(len(val)-1,len(val)-1-npc,-1)
    assert val[select].min()>1.e-12
    V=vec[:,select];V*=np.sign(V[np.argmax(abs(V),axis=0),np.arange(npc)])[None]
    F=K[:,idx];B=F-F.mean(1)[:,None]-center[None,:]+overall
    return (np.dot(B,V)/np.sqrt(val[select])).reshape(40,8,npc)
def standard(v,train):
    s=train.std(0);return np.where(s>1.e-7,(v-train.mean(0))/np.maximum(s,1.e-7),0).clip(-6,6)
def inputs(a,K,tr):
    p=framepc(K,tr*8+7)
    z=np.concatenate([a['proprio'],a['action'],p],axis=2)
    z=standard(z,z[tr,-1])
    task=np.eye(10)[a['task']]
    task[:,np.setdiff1d(range(10),np.unique(a['task'][tr]))]=0
    clock=standard(a['clock'][:,None],a['clock'][tr,None])
    return torch.tensor(z,dtype=torch.float32),torch.tensor(np.c_[task,clock],dtype=torch.float32)
class Reader(nn.Module):
    def __init__(self,d=24):
        super().__init__();self.rec=nn.GRU(d,24,batch_first=True);self.head=nn.Linear(35,7)
    def forward(self,x,c):
        h=self.rec(x)[0]
        return self.head(torch.cat([h[:,-1],c],1)),h
def fit(seq,cond,tr,ytr,seed):
    torch.manual_seed(seed);model=Reader(seq.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=.01,foreach=False)
    y=torch.tensor(ytr,dtype=torch.float32);w=(1+y[:,0]);w/=w.sum()
    for _ in range(60):
        f,_=model(seq[tr],cond[tr])
        loss=(w*nn.functional.binary_cross_entropy_with_logits(f,y,reduction='none').mean(1)).sum()
        opt.zero_grad();loss.backward();opt.step()
    model.eval();model.requires_grad_(False)
    with torch.inference_mode():v,h=model(seq,cond)
    return torch.sigmoid(v).numpy(),h.numpy(),model
