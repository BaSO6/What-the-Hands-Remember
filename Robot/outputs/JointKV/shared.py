"""Absolute Jacobian on the 288-command grid, with one shared prompt-cache edit.
No edit to first-action logits. At the final layer the K,V of suffix tokens
for a given path depend only on frozen earlier layers, so no missing KV terms.
"""
from jacobian import *
from nullspace import solve,mul
AXES='x y z rx ry rz g'.split()
def data():
    table=rows(OUT/'high'/'scores.csv')
    T=[tuple(int(x[k]) for k in AXES) for x in table]
    h={(int(x['ms']),int(x['id'])):int(x['mug']) for x in rows(OUT/'high'/'physics.csv')}
    H=np.array([[h[ms,i] for i in range(len(T))] for ms in range(50,251,50)])
    return table,T,H

def factors(T):
    # A conditional factor for each observed edge, with one odds contrast for g.
    return sorted({(t[:k],t[k] if k<6 else -1) for t in T for k in range(1,7)})

def base(b,T,vals,keys):
    idx={k:i for i,k in enumerate(keys)}
    B=np.zeros((len(T),len(keys)));p=[]
    for i,t in enumerate(T):
        lp=b.sc.at(())[t[0]].item()
        for k in range(1,6):
            j=idx[t[:k],t[k]]
            lp+=vals[j]
            B[i,j]=1.
        j=idx[t[:6],-1]
        sign=1 if t[6]>=31809 else -1
        L=vals[j]
        B[i,j]=sign*expit(-sign*L)
        p.append(math.exp(lp-np.logaddexp(0.,-sign*L)))
    return np.array(p),B

def observed(b,T,z):
    lp={}
    t0=tuple(b.sc.input['token_ids'])
    greedy=(t0[0],)
    for t in b.sc.nodes[1:]:
        v=b.run(t,z)
        lp[t]=v.log_softmax(0) if len(t)<6 else odds(v)
        if t==greedy:greedy+=(int(v.argmax()),)
    while len(greedy)<7 and greedy in lp:
        t=greedy
        greedy+=(int(b.run(t,z).argmax()),)
    vals=[float(lp[t][a] if a>=0 else lp[t]) for t,a in factors(T)]
    p,_=base(b,T,vals,factors(T))
    try:gi=T.index(greedy[:6]+((31872 if greedy[6]>=31809 else 31744),))
    except (IndexError,ValueError):gi=-1
    return p,gi,' '.join(map(str,greedy))

def collect(b,T,path,prec):
    keys=factors(T)
    n=len(keys);m=b.prompt.numel()
    vals=[]
    A=np.lib.format.open_memmap(path/(prec+'.npy'),mode='w+',shape=(n,m),dtype='float32')
    for j,(t,y) in enumerate(keys):
        if j%50==0:print(prec,'VJP',j,n,flush=True)
        v,g=b.backward(t,odds if y==-1 else lambda l:l.log_softmax(0)[y])
        A[j]=g.float().numpy().reshape(-1)
        vals.append(v)
    A.flush()
    p,B=base(b,T,vals,keys)
    K,V=gram(A)
    u=np.linalg.cholesky(K+V)
    J=p[:,None]*(mul(B,u))
    print(prec,'shape',A.shape,'maxDiff',b.err,'condition',np.linalg.cond(u))
    return A,np.array(vals),p,B,K,V,u,J

def gram(A):
    result=[]
    n,m=A.shape
    for start in (0,m//2):
        G=np.zeros((n,n))
        for j in range(start,start+m//2,16384):
            D=A[:,j:min(start+m//2,j+16384)].astype(float)
            X=torch.from_numpy(D)
            G+=(X@X.T).numpy()
        result.append(G)
    return result

def restore(a,A):
    n,m=A.shape
    u=np.zeros(m)
    for j in range(0,m,16384):u[j:j+16384]=mul(a,A[:,j:j+16384].astype(float))
    return u

def measure(b,out,raw,prec):
    table,T,H=data()
    b.bind('26_t06',STORE/'high'/'main')
    A,vals,p,B,K,V,F,J=collect(b,T,raw,prec)
    p0,gid,gpath=observed(b,T,b.prompt)
    require(np.allclose(p,p0,atol=0.,rtol=1e-11),'zero step')
    if prec=='bf16':
        require(np.allclose(p,[float(x['p']) for x in table],atol=0.,rtol=1e-11),'scored p')
    C=marginal_matrix(T)
    recs=[];steps=[];coef=[];directions=[]
    for ti,h in enumerate(H):
        ms=50*(ti+1)
        for scope in ['absolute','conditional']:
            r=solve(p,J,T,h,scope)
            recs.append(dict(precision=prec,scope=scope,ms=ms,base=r['baseline'],mass=r['mass'],
                    rank=r['rank'],unconstrained=r['gradient_norm'],unit_gain=r['unit_gain'],
                    residual=r['marginal_residual_inf'],mass_slope=r['mass_derivative'],
                    min_gain=min(d['unit_gain'] for d in r['sensitivity']),max_gain=max(d['unit_gain'] for d in r['sensitivity']),
                    n_factors=len(vals),n_KV=A.shape[1],max_logit_difference=b.err,greedy0=gid))
            print(recs[-1],flush=True)
            if scope!='absolute':continue
            d=r['direction']
            alpha=np.linalg.solve(F.T,d)
            coef.append(alpha)
            directions.append(d)
            # Test two predetermined times by actual inference, no linearization.
            if ti not in (0,3):continue
            u=restore(alpha,A)
            require(abs(np.linalg.norm(u)-1)<1e-7,'unit norm')
            for t in ([-1.,-.1,.1,1.] if prec=='bf16' else [-.1,-.01,.01,.1]):
                z,length,align=b.edit(u,t)
                q,gi,gp=observed(b,T,z)
                delta=q-p
                steps.append(dict(precision=prec,ms=ms,step=t,realized_norm=length,realized_dot=align,
                                  actual=h@delta,pred=t*r['unit_gain'],max_marginal_drift=np.max(abs(mul(C,delta))),
                                  delta_mass=delta.sum(),l1=np.abs(delta).sum(),greedy_id=gi,greedy_prefix=gp,
                                  greedy_contact=int(h[gi]) if gi>=0 else -1))
    np.savez_compressed(out/(prec+'.npz'),p=p,B=B,K=K,V=V,F=F,J=J,C=C,H=H,T=T,vals=vals,
                direction=directions,alpha=coef,shape=b.shape)
    savecsv(out/(prec+'_summary.csv'),recs)
    savecsv(out/(prec+'_steps.csv'),steps)
    print(prec,'done',time.time(),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    out=OUT/'g2'/'shared'
    raw=STORE/'derivatives'/'shared'
    if len(sys.argv)>1:out=Path(sys.argv[1]);raw=out/'raw'
    out.mkdir(exist_ok=True,parents=True);raw.mkdir(exist_ok=True,parents=True)
    b=Block()
    measure(b,out,raw,'bf16')
    b.upcast()
    measure(b,out,raw,'fp32')
