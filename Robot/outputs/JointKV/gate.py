"""Exact support of a prefix-gated edit: edit prompt KV only when computing b7
and only for 13 fixed b1:6. All candidate gripper aliases included.
"""
from jacobian import *
from nullspace import mul

def labels(name):
    D=design(name)
    local=read(G/'physics'/(D[0]['world']+'.json'))
    by={}
    for r in D:
        t=tuple(r['token_ids'][:6])
        by.setdefault(t,{})[int(r['action'][6])]=int(bool(local['responses'][r['id']]['touch']))
    return {t:v for t,v in by.items() if len(v)==2}

def run(b,name,out,raw,prec):
    b.bind(name,STORE/'strict4')
    h=labels(name)
    T=list(h)
    require(len(T)==13 and T[0]==b.sc.greedy[:6] and b.sc.greedy==tuple(b.sc.input['token_ids']),'prefix')
    L=[];m=[];grads=[]
    for t in T:
        l,d=b.backward(t,odds)
        L.append(l)
        grads.append(d.flatten())
        m.append(math.exp(sum(b.sc.at(t[:i])[a].item() for i,a in enumerate(t))))
    m=np.array(m); L=np.array(L)
    slope=m*expit(L)*expit(-L)
    dh=np.array([h[t][1]-h[t][-1] for t in T])
    D=torch.stack(grads);del grads
    prefix=name+'_'+prec
    torch.save(dict(tokens=T,dlogodds=D,prompt_shape=list(b.shape)),raw/(prefix+'.pt'))
    d=D.float().numpy().astype(float);del D
    split=d.shape[1]//2
    a=mul(slope,d)
    g=mul((dh*slope),d)
    v=g-(mul(g,a))/(mul(a,a))*a
    v-=(mul(v,a))/(mul(a,a))*a
    gain=float(np.linalg.norm(v))
    u=v/gain if gain>1e-13*np.linalg.norm(g) and gain>0 else v*0
    gain=float(mul(g,u))
    K=mul(d[:,:split],d[:,:split].T)
    V=mul(d[:,split:],d[:,split:].T)
    deriv=mul(d,u)
    F=np.linalg.cholesky(K+V)
    J=slope[:,None]*F
    r=project(mul(dh,J),J.sum(0,keepdims=True))
    require(abs(r['unit_gain']-gain)<max(1e-10*float(np.linalg.norm(g)),1e-50),'projection')
    np.savez(out/(prefix+'.npz'),K=K,V=V,p6=m,log_odds=L,slope=slope,delta_h=dh,tokens=T,
             Jplus=J,direction=r['direction'],dplus=deriv*slope,prompt_shape=b.shape)
    base=dict(world=name,precision=prec)
    rec=dict(**base,checked=b.ncheck,max_logit_difference=b.err,coordinates=len(a),
             gate_mass=m.sum(),gate_minus_mass=m@expit(-L),delta_h_nonzero=int(np.count_nonzero(dh)),
             norm_CJ=np.linalg.norm(a),norm_g=np.linalg.norm(g),unit_gain=gain,
             ratio=gain/np.linalg.norm(g) if np.any(g) else 0.,residual=abs(mul(a,u)),
             norm_u_K=np.linalg.norm(u[:split]),norm_u_V=np.linalg.norm(u[split:]))
    print(rec,flush=True)
    detail=[dict(**base,prefix=' '.join(map(str,t)),p6=m[i],log_odds=L[i],qminus=expit(-L[i]),
                 hplus=h[t][1],hminus=h[t][-1],dpplus=deriv[i]*slope[i]) for i,t in enumerate(T)]
    del d
    result=[]
    if gain>0:
        for step_size in ([-2.,-0.5,-0.1,0.1,0.5,2.] if prec=='bf16' else [-.1,-.01,.01,.1]):
            z,length,align=b.edit(u,step_size)
            logits=[b.run(t,z) for t in T]
            pert=np.array([odds(l).item() for l in logits])
            delta=m*np.where(L>0,expit(-L)-expit(-pert),expit(pert)-expit(L))
            result.append(dict(**base,step=step_size,realized_norm=length,realized_dot=align,
                   Dg=delta.sum(),Dhit=delta@dh,pred=step_size*gain,TV_joint=np.abs(delta).sum(),
                   greedy7=int(logits[0].argmax()),greedy7_base=int(b.run(T[0]).argmax())))
    return rec,detail,result

if __name__=='__main__':
    torch.set_num_threads(4)
    out=OUT/'g2'/'grip'
    raw=STORE/'derivatives'/'grip'
    if len(sys.argv)>1:out=Path(sys.argv[1]);raw=out/'raw'
    out.mkdir(parents=True,exist_ok=True);raw.mkdir(parents=True,exist_ok=True)
    recs=[];detail=[];fd=[]
    b=Block()
    for prec in ['bf16','fp32']:
        if prec=='fp32':b.upcast()
        for name in PICKS:
            rec,pr,res=run(b,name,out,raw,prec)
            recs.append(rec);detail.extend(pr);fd.extend(res)
    savecsv(out/'summary.csv',recs)
    savecsv(out/'prefixes.csv',detail)
    savecsv(out/'steps.csv',fd)
