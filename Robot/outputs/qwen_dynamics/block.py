"""Second moment intervention across rank coordinates; unmodified moments."""
from common import *
def path(d,seed,p,rot,variant):
    a,b=init(seed)
    if rot:a=h4()@a
    m=[torch.zeros_like(x) for x in (a,b)]
    v=[torch.zeros_like(x) for x in (a,b)]
    def upd(i,x,g,s):
        m[i]=b1*m[i]+(1-b1)*g
        v[i]=b2*v[i]+(1-b2)*g.square()
        z=v[i]/(1-b2**s)
        if variant=='all' or (s<=4 and variant=='early') or (s>4 and variant=='late'):
            z=z.mean(dim=i,keepdim=True)
        return x*(1-lr*wd)-lr*(m[i]/(1-b1**s))/(z.sqrt()+eps)
    y=[]
    for s in range(1,17):
        ga,gb=torch.autograd.grad(d.obj((a,b),p),(a,b))
        with torch.no_grad():
            a=upd(0,a,ga,s).requires_grad_()
            b=upd(1,b,gb,s).requires_grad_()
            if variant=='base' and not rot or s==16:y.append(d.pan.measure((a,b))[1])
    return torch.stack(y)
def run(tag):
    pan=data(tag)
    rows=[];start=time.time()
    for seed in P['seeds']:
        for i in range(32):
            d=Design(pan,i,1)
            vals={}
            for variant in ('base','all','early','late'):
                for rot in (0,1):
                    y=path(d,seed,d.p1,rot,variant)-path(d,seed,d.p0,rot,variant)
                    vals[variant+str(rot)]=y[-1]
                    if variant=='base' and not rot:
                        for s,x in enumerate(y,1):vals['s'+str(s)]=x
            rows.append(frame(tag,seed,i,**vals))
        print(tag,seed,time.time()-start,flush=True)
    pd.concat(rows).to_csv(RES/f'blocks_{tag}.csv',index=False)
if __name__=='__main__':
    run(sys.argv[1])
