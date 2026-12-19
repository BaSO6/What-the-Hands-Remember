"""Ordinary single-source training. Explicit tape interventions and end-to-end tangents."""
from common import *
from torch.autograd.functional import jvp
def trajectory(d,seed,l,mode='base',tape=None,record=True):
    a,b=init(seed)
    ma,va=torch.zeros_like(a),torch.zeros_like(a)
    mb,vb=torch.zeros_like(b),torch.zeros_like(b)
    p=d.p0+l*d.dp
    rho={'base':0.,'pool01':.01,'pool1':1.,'fixedA':0.}[mode]
    states=[]
    def opt(w,g,m,v,s):
        m=b1*m+(1-b1)*g
        v=b2*v+(1-b2)*g.square()
        vhat=v/(1-b2**s)
        if rho:vhat=(1-rho)*vhat+rho*vhat.mean()
        u=(m/(1-b1**s))/(vhat.sqrt()+eps)
        return w*(1-lr*wd)-lr*u,m,v
    for s in range(1,17):
        if tape is None:
            ga,gb=torch.autograd.grad(d.obj((a,b),p),(a,b),create_graph=torch.is_tensor(l))
        else:ga,gb=tape[s-1]
        if mode!='fixedA':
            if s==1:a=a*(1-lr*wd)
            else:a,ma,va=opt(a,ga,ma,va,s)
        b,mb,vb=opt(b,gb,mb,vb,s)
        if record:states.extend([a,b,ga,gb])
    if record:return tuple(states)
    return d.pan.measure((a,b))[0]
def probe(pan,state):
    return scores(pan.probe,state,2)[pan.n,pan.labels]
def pack(v):return [v[k:k+4] for k in range(0,len(v),4)]
def evaluation(tag):
    pan=data(tag)
    output=[];start=time.time()
    for seed in P['seeds']:
        for i in range(32):
            d=Design(pan,i,0)
            for mode in ('base','pool01','pool1','fixedA'):
                neutral,tangent=jvp(lambda l:trajectory(d,seed,l,mode),torch.tensor(0.),torch.tensor(1.))
                end=tuple(x.detach() for x in trajectory(d,seed,1.,mode))
                rep=pack(trajectory(d,seed,0.,mode,[tuple(t+u for t,u in zip(a[2:],b[2:])) for a,b in zip(pack(neutral),pack(tangent))]))
                if mode=='base':
                    z0=stock(d,seed,d.p0,steps=range(1,17))
                    z1=stock(d,seed,d.p1,steps=range(1,17))
                for s,(n,c,dt,re) in enumerate(zip(pack(neutral),pack(end),pack(tangent),rep),1):
                    if mode!='base' and s!=16:continue
                    a,b=n[:2];da,db=dt[:2];ea,eb=c[0]-a,c[1]-b
                    if mode=='base':
                        err=max(float((x-y).abs().max()) for ab,ab2 in [(n,z0[s]),(c,z1[s])] for x,y in zip(ab,ab2))
                        assert err<1e-9
                        actual=probe(pan,z1[s])-probe(pan,z0[s])
                    else:
                        err=np.nan;actual=probe(pan,c[:2])-probe(pan,n[:2])
                    def endpoint(A,B):
                        return probe(pan,(A,B))
                    fb=jvp(endpoint,(a,b),(da,db))[1]
                    lin=jvp(endpoint,(a,b),(ea,eb))[1]
                    def eff(A,B):
                        # Linear response in W = 2BA in the chord direction including the bilinear term.
                        x,h=pan.probe
                        v=2*((x@A.T)@B.T-(x@a.T)@b.T)
                        return jvp(lambda u:scores((x,u),None,2)[pan.n,pan.labels],h,v)[1]
                    lw=eff(*c[:2])
                    replay_lin=jvp(endpoint,(a,b),(re[0]-a,re[1]-b))[1]
                    replay=endpoint(*re[:2])-endpoint(a,b)
                    output.append(frame(tag,seed,i,mode=mode,step=s,y=actual,fb=fb,lin_ab=lin,lin_W=lw,lin_replay=replay_lin,
                        replay=replay,stock_error=err,gradnorm=float(n[3].norm()),gradchange=float(dt[3].norm()),dotnorm=float(db.norm()),
                        dbnorm=float(eb.norm()),danorm=float(da.norm()),anorm=float(ea.norm())))
        print('trajectory',tag,seed,time.time()-start,flush=True)
    pd.concat(output).to_csv(RES/f'trajectory_{tag}.csv',index=False)
def integral(tag,n=16):
    pan=data(tag);out=[];start=time.time()
    # Fixed Legendre rule over the mixture path plus evaluation knots. Additional 8-point rule.
    nodes=[(0,l,0.) for l in [0.,.02,.2,.5,1.]]
    for order in (8,n):
        pts,wts=np.polynomial.legendre.leggauss(order)
        nodes.extend((order,float((x+1)/2),float(w/2)) for x,w in zip(pts,wts))
    for seed in P['seeds']:
        estimates=[]
        for i in range(32):
            d=Design(pan,i,0)
            rows=[]
            for order,l,w in nodes:
                y,g=jvp(lambda l:trajectory(d,seed,l,record=False),torch.tensor(l),torch.tensor(1.))
                assert torch.isfinite(g).all()
                rows.append(torch.stack([y,g]))
            estimates.append(torch.stack(rows))
            if i%8==0:print('integrate',tag,seed,i,time.time()-start,flush=True)
        data_np=torch.stack(estimates).numpy()
        np.savez_compressed(RES/f'path_{tag}_{seed}.npz',path=data_np,nodes=nodes)
if __name__=='__main__':
    for tag in sys.argv[2:] or 'ABC':
        (evaluation if sys.argv[1]=='trajectory' else integral)(tag)
