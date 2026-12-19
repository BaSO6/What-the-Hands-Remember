from base import *
torch.use_deterministic_algorithms(True)
torch.set_default_dtype(torch.float64)
ranks=[2,4,8,24]
modes=['PCA','Random','Global','Cond','GlobalCond','CondGlobal','Dual','Adapter','GlobalDual']
D=torch.tensor(np.array([np.eye(6)[i]-np.eye(6)[j] for i,j in itertools.combinations(range(6),2)]))
def value(q,g):
 return q.expand(len(g),-1,-1) if q.ndim==2 else q[g]
def apply(x,g,q,tanh=False):
 q=value(q,g);b=(x[:,None]@q)
 if tanh:b=torch.tanh(b)
 return (b@q.transpose(-2,-1))[:,0,:]
def spread(c,x):
 g=c[:,[-1]]
 return torch.cat((c,x*(1-g),x*g),dim=1)
def one(x,c,target,mode,r,seed,tr,te,fix=None):
 start=time.perf_counter()
 torch.manual_seed(seed)
 m=nn.Linear(84,6);n=nn.Linear(84,6)
 n.load_state_dict(m.state_dict())
 g=c[:,-1].long()
 tensors=list(m.parameters())+list(n.parameters())
 separate=mode in ['GlobalCond','CondGlobal','Dual','GlobalDual']
 W=[];offset=[]
 def block(conditional,k):
  shape=(2,24,k) if conditional else (24,k)
  par=nn.Parameter(torch.randn(shape)/np.sqrt(24));W.append(par);tensors.append(par)
 if fix is not None:pass
 elif mode=='PCA':fix=[torch.linalg.svd(x[tr],full_matrices=False)[2][:r].T]
 elif mode=='Random':fix=[torch.linalg.qr(torch.randn(24,r)).Q]
 elif mode in ('Global','Cond','Adapter'):block(mode!='Global',r)
 elif separate:
  block(mode in ['CondGlobal','Dual'],r//2);block(mode in ['GlobalCond','Dual'],r//2)
 def qr():
  if fix is not None:return fix
  if mode=='Adapter':return W
  return [torch.linalg.qr(p,mode='reduced').Q for p in W]
 def forward(u,v,qs):
  h=v[:,-1].long()
  z0=apply(u,h,qs[0],mode=='Adapter') if qs else u
  z1=apply(u,h,qs[1]) if len(qs)==2 else z0
  return m(spread(v,z0)),n(spread(v,z1))
 def losses(z,c0,y,qs):
  a,b=forward(z,c0,qs)
  return (a-y).square().mean(),((b-y)@D.T).square().mean()
 opt=torch.optim.AdamW(tensors,lr=.015,weight_decay=.01,foreach=False)
 xt,ct,yt=x[tr],c[tr],target[tr]
 cosines=[]
 for epoch in range(60):
  opt.zero_grad();lg,lr=losses(xt,ct,yt,qr())
  if mode in ['Cond','Global'] and epoch in [0,29,59]:
   l1=torch.autograd.grad(lg,W[0],retain_graph=True)[0]
   l2=torch.autograd.grad(lr,W[0],retain_graph=True)[0]
   cosines.append(float(nn.functional.cosine_similarity(l1.flatten(),l2.flatten(),dim=0)))
  (.5*(lg+lr)).backward();opt.step()
 qs=[q.detach() for q in qr()]
 u=xt.detach().requires_grad_(True)
 lg,lr=losses(u,ct,yt,qs)
 xg=torch.autograd.grad(lg,u,retain_graph=True)[0];xr=torch.autograd.grad(lr,u)[0]
 coss=nn.functional.cosine_similarity(xg,xr,dim=1)
 # Jacobians are for the actual fitted functions. No evaluation outcomes in geometry.
 def jac(i):
  def fun(z):
   f,b=forward(z[None],ct[i:i+1],qs)
   return torch.cat((f.ravel(),(b@D.T).ravel()))
  return torch.autograd.functional.jacobian(fun,xt[i],vectorize=True).detach()
 ids=list(range(len(tr))) if mode=='Adapter' else [int(torch.where(ct[:,-1]==b)[0][0]) for b in [0,1]]
 J=torch.stack([jac(i) for i in ids])
 params=dict(mW=m.weight.detach().numpy(),mb=m.bias.detach().numpy(),nW=n.weight.detach().numpy(),nb=n.bias.detach().numpy(),J=J.numpy(),J_idx=tr[np.array(ids)])
 for j,q in enumerate(qs):params['Q'+str(j)]=q.numpy()
 angles=[]
 if len(qs)==2:
  for v in range(2):
   a,b=[q[v] if q.ndim==3 else q for q in qs]
   angles.append(torch.rad2deg(torch.acos(torch.linalg.svdvals(a.T@b).clip(0,1))).numpy())
  params['angles']=np.stack(angles)
 with torch.no_grad():gate,rank=forward(x[te],c[te],qs)
 gate,rank=gate.numpy(),rank.numpy()
 gs=np.c_[np.zeros(len(te)),gate];rs=np.c_[np.zeros(len(te)),rank]
 ch=np.where(gate.max(1).round(10)>0,rank.round(10).argmax(1)+1,0)
 model=dict(nparam=sum(v.numel() for v in tensors),mac=1008+(0 if mode=='Full' else 48*r),grad_cos=float(coss.mean()),neg_grad=float((coss<0).double().mean()),W_initial=cosines[0] if cosines else '',W_mid=cosines[1] if cosines else '',W_final=cosines[2] if cosines else '',angle=float(np.mean(angles)) if angles else '',fit_and_jac_s=time.perf_counter()-start)
 return gs,rs,ch,model,params,qs
def spectral(J,c,tr,te,x,tag):
 out=[]
 for name,j in [('Gate',J[:,:6]),('Rank',J[:,6:])]:
  cov=np.einsum('cij,cik->cjk',j,j)
  assert np.isfinite(cov).all()
  frac=c[tr,-1].mean().item();prob=np.array([1-frac,frac]);pooled=np.einsum('c,cij->ij',prob,cov)
  val,evec=np.linalg.eigh(pooled)
  for r in [1,2,4,8,16,24]:
   ep=np.linalg.eigvalsh(cov)[:,-r:].sum(1)
   ep0=np.einsum('ij,cik,kj->c',evec[:,-r:],cov,evec[:,-r:])
   gap=prob@ep-val[-r:].sum()
   assert np.isclose(gap,prob@(ep-ep0)) and gap>-1e-9
   out.append(dict(**tag,head=name,rank=r,train_n=len(tr),p1=frac,gamma=gap,trace=np.trace(pooled),gamma_fraction=gap/np.trace(pooled),local0=ep[0]-ep0[0],local1=ep[1]-ep0[1],test_1=int(c[te,-1].sum())))
 return out
def run():
 start=time.perf_counter()
 f=dict(np.load(I/'frozen.npz'))
 assert digest(I/'frozen.npz')=='c398dfda5892b94b0b14b439a1b6ce89aed87d5af1f51d0d02c7957c5feae296'
 out=[];logs=[];spectra=[];stash={};nf=0
 for sc,t,e,tr,te in folds():
  for seed in seeds:
   tg=f'{sc}_{t}_{seed}';tag=dict(scope=sc,fold=t,seed=seed)
   assert np.array_equal(f[tg+'_tr'],tr) and np.array_equal(f[tg+'_te'],te)
   x=torch.tensor(f[tg+'_x'],dtype=torch.float64);x=x-x[tr].mean(0);x=x/x[tr].square().mean().sqrt()
   gap=np.abs(a['proprio'][:,-1,-2]-a['proprio'][:,-1,-1]);cut=np.median(gap[tr])
   c=torch.tensor(np.c_[f[tg+'_current'],gap>cut],dtype=torch.float64)
   target=torch.tensor(G[:,1:],dtype=torch.float64);stash[tg+'_cut']=np.array(cut)
   z=np.zeros(len(te),int)
   def train(mode,r,fix=None):
    nonlocal nf
    g,v,actions,diag,par,qs=one(x,c,target,mode,r,seed,tr,te,fix)
    nf+=1
    if mode=='Full':spectra.extend(spectral(par['J'],c,tr,te,x,tag))
    gate_err=np.mean((g[:,1:]-G[te,1:])**2)
    pred=v[:,1:]@D.numpy().T;truth=G[te,1:]@D.numpy().T
    ok=truth!=0;correct=((pred*truth>0)+.5*(pred==0))*ok
    logs.append(dict(**tag,mode=mode,rank=r,**diag,gate_mse=gate_err,rank_mse=np.mean((pred-truth)**2),correct=correct.sum(),pairs=ok.sum(),hits=int((G[te,actions]==G[te].max(1)).sum()),U=G[te,actions].sum()))
    for nm,val in par.items():stash[tg+f'_{mode}_{r}_'+nm]=val
    record(out,sc,f'A3.r{r}.{mode}',seed,te,v,actions,z,'NOOP','pair_rank_score',g,v)
    return qs
   train('Full',24)
   for r in ranks:
    for mode in modes:
     qs=train(mode,r)
     if mode=='Dual':
      train('SelfRead',r,qs)
      train('CrossRead',r,list(reversed(qs)))
  savep(M/f'A3_{sc}_{t}.npz',stash);stash.clear()
  print(sc,t,nf,round(time.perf_counter()-start,2),flush=True)
 csvout(O/'A3.csv',out);csvout(O/'geometry.csv',logs);csvout(O/'gamma.csv',spectra)
 write(O/'a3_cost.json',dict(fits=nf,seconds=time.perf_counter()-start))
if __name__=='__main__':run()
