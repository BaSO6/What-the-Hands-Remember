"""Two-prefix gate at b6. Use the same prompt-cache change at both prefixes.
All b7 conditionals frozen. Bound the impact of every unobserved token using
the signed b6 mass change. A finite-step feasibility test, selected in sample.
"""
from shared import data
from jacobian import *
from nullspace import mul

IDS=(14,23)
Z=(31861,31859)
SHIFT=0.000325
STEPS=24

def measure(lp,L,W,known,grip,H,base):
    # W is the unedited b1:5 probability. lp and L are 2 x 32064 logits.
    D=(torch.softmax(L,1)-torch.softmax(lp,1)).numpy()*W[:,None]
    pooled=np.zeros((2,255))
    index=np.clip(31999-np.arange(32064),0,254)
    for i in range(2):pooled[i]=np.bincount(index,weights=D[i],minlength=255)
    rz_tv=.5*np.abs(pooled.sum(axis=0)).sum()
    seen=D[:,known][:,:,None]*grip
    dH=np.einsum('ijk,mijk->m',seen,H)
    dg=seen[:,:,1].sum()
    U=D.copy();U[:,known]=0
    lo=U[U<0].sum();hi=U[U>0].sum()
    g_tv=max(abs(dg+lo),abs(dg+hi))
    details=dict(**base,rz_tv=rz_tv,g_tv_upper=g_tv,tail_lo=lo,tail_hi=hi,
                 sum_drift=np.max(abs(D.sum(axis=1))),token6_tv=.5*np.abs(D).sum(),
                 dg_minus_known=dg,**{f'known{50*(j+1)}':v for j,v in enumerate(dH)},
                 **{f'd{i}_{k}':D[i,k] for i in range(2) for k in Z})
    return details,D

def run(b,out,raw,prec):
    b.bind('26_t06',STORE/'high'/'main')
    table,T,h=data()
    t=[T[12*i][:5] for i in IDS]
    known=[T[j][5] for j in range(0,12,2)]
    W=np.array([math.exp(sum(b.sc.at(path[:j])[v].item() for j,v in enumerate(path))) for path in t])
    grip=np.array([float(x['p']) for x in table]).reshape(24,6,2)[list(IDS)]
    grip/=grip.sum(2,keepdims=True)
    H=h.reshape(5,24,6,2)[:,list(IDS)]
    L=torch.stack([b.run(path) for path in t])
    gold=torch.stack([b.sc.logits[b.sc.lookup[path]] for path in t])
    if prec=='bf16':require(torch.equal(gold,L),'baseline')
    chosen=L.topk(18,dim=1).indices
    def focus(values):return torch.gather(values,1,chosen).numpy().reshape(-1)
    target=L.clone()
    if prec=='bf16':
        # Best match of the four unnormalized mass transfers on the BF16
        # logit lattice within the indicated search ranges, not a claim
        # about the optimizer of the nonlinear KV problem.
        a,c=(W[:,None]*L.softmax(1).numpy())[:,Z[0]]
        x,y=(W[:,None]*L.softmax(1).numpy())[:,Z[1]]
        def spread(steps):
            i,j,k,l=steps
            v=[-a*math.expm1(-i/8),x*math.expm1(j/8),c*math.expm1(k/8),-y*math.expm1(-l/8)]
            return (max(v)-min(v))/min(v)
        i,j,k,l=min(itertools.product(range(1,26),range(1,6),range(1,23),range(1,13)),key=spread)
        print('BF16 logit steps',i,j,k,l,flush=True)
        target[:,list(Z)]+=torch.tensor([[-i,j],[k,-l]],dtype=torch.double)/8
    else:
        for i in range(2):
            for j,k in enumerate(Z):
                target[i,k]+=math.log1p((-1)**(1+i+j)*SHIFT/(W[i]*L[i].softmax(0)[k].item()))
    grad=[]
    for i,path in enumerate(t):
        for tok in chosen[i]:
            val,g=b.backward(path,lambda l:l[tok])
            require(val==L[i,tok].item(),'mismatch')
            grad.append(g.float().numpy().reshape(-1))
    D=np.array(grad)
    del grad
    G=np.zeros((len(D),len(D)))
    for j in range(0,D.shape[1],32768):
        d=torch.from_numpy(D[:,j:j+32768]).double()
        G+=(d@d.T).numpy()
    eps=np.trace(G)/len(D)*1e-6
    inv=np.linalg.inv(G+np.eye(len(G))*eps)
    def apply(coef):
        u=np.zeros(D.shape[1])
        for j in range(0,len(u),32768):
            u[j:j+32768]=mul(coef,D[:,j:j+32768].astype(float))
        return u
    coef=np.zeros(len(D))
    logits=L.clone()
    track=[];best=None
    for it in range(STEPS):
        err=focus(target-logits)
        coef+=.72*mul(inv,err)
        u=apply(coef)
        z,length,_=b.edit(u,1.)
        logits=torch.stack([b.run(path,z) for path in t])
        rec,delta=measure(L,logits,W,known,grip,H,dict(precision=prec,iteration=it+1,
                intended_norm=np.linalg.norm(u),realized_norm=length,max_logit_error=abs(focus(target-logits)).max()))
        track.append(rec)
        # Pick by 4-cell transfer fidelity (no contact labels in this score).
        goal=np.array([[-1.,1.],[1.,-1.]])*SHIFT
        cost=np.abs(delta[:,Z]-goal).sum()+np.abs(np.delete(delta,Z,axis=1)).sum()
        if best is None or cost<best[0]:best=(cost,rec,z,coef.copy(),logits.clone())
        if it%5==0:print(prec,it+1,rec['rz_tv'],rec['tail_lo'],rec['tail_hi'],rec['known50'],length)
    cost,rec,z,coef,logits=best
    require(torch.equal(logits,torch.stack([b.run(s,z) for s in t])),'repeat')
    dz=(z.float()-b.prompt.float()).cpu().numpy()
    np.savez_compressed(raw/(prec+'.npz'),dz=dz)
    np.savez_compressed(out/(prec+'.npz'),baseline=L.numpy(),edited=logits.numpy(),goal=target.numpy(),
        W=W,known=known,grip=grip,H=H,chosen=chosen.numpy(),prefixes=t,G=G,coef=coef)
    print('best',rec)
    return track,rec

if __name__=='__main__':
    torch.set_num_threads(4)
    out=OUT/'g2'/'rotation'
    raw=STORE/'derivatives'/'rotation'
    if len(sys.argv)>1:out=Path(sys.argv[1]);raw=out/'raw'
    out.mkdir(parents=True,exist_ok=True);raw.mkdir(parents=True,exist_ok=True)
    b=Block()
    track=[];bests=[]
    for prec in ('bf16','fp32'):
        if prec=='fp32':b.upcast()
        a,r=run(b,out,raw,prec)
        track.extend(a);bests.append(r)
    savecsv(out/'steps.csv',track)
    savecsv(out/'selected.csv',bests)
