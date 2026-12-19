"""Centered coding, and query uncertainty from dispersion across calibration states."""
from coder import *
from packet import quant
def prepare_center(x):
    base=x[:,1:257].float().mean(1).bfloat16()
    center=base.float()[:,None,:]
    n=x.shape[1]
    z=(x.float()-center).reshape(-1,128)
    items=[];errors=[]
    for k in BITS[:-1]:
        code,s,_=quant(z,int(k))
        back=(s.float()*(code.float()-2**(int(k)-1)+.5)).reshape_as(x)
        y=(center+back).bfloat16()
        items.append((code,s,y.reshape(-1,128)))
        errors.append((y.float()-x.float()).square().sum(-1))
    errors.append(torch.zeros_like(errors[0]))
    return base,(items,torch.stack(errors,2).view(-1,len(BITS)).double().numpy())
def components(x,info):
    items,err=info;n=x.shape[1]
    s,q=bank(n)
    K,V=x.float().chunk(2,dim=0)
    L=q@K.transpose(1,2);a=L.softmax(-1);O=a@V
    dist=(O.square().sum(2,keepdim=True)+V.square().sum(2)[:,None,:]-2*(O@V.transpose(1,2))).clamp_min_(0)
    # Query ambiguity at the same generated depth. Half of between-state variance
    # is used as residual drift about each of the prototype centers.
    variance=q.reshape(32,4,6,128).var(1,unbiased=False).mean(2).repeat(1,4).unsqueeze(-1)*.5
    L=L.double();a=L.softmax(-1)
    delta=[]
    for i,(_,_,u) in enumerate(items):
        k=u[:32*n].view(32,n,128).float()
        d=(q@k.transpose(1,2)).double()-L
        sig=(variance*torch.from_numpy(err[:32*n,i].reshape(32,1,n))).sqrt()
        def error(z):
            f=a*torch.expm1(z)
            return (f/(1+f).clamp_min(1.e-15)).square()
        delta.append(.5*(error(d+sig)+error(d-sig))*dist.double())
    delta.append(torch.zeros_like(delta[0]))
    return s,torch.stack(delta,3),a.square()
def encode(x,methods):
    x=x.contiguous().view(64,-1,128)
    center,info=prepare_center(x)
    s,diff,att=components(x,info)
    n=x.shape[1];err=info[1]
    for name in methods:
        w=(directory/(name+'.bin')).read_bytes()
        prior=torch.tensor(np.frombuffer(w,dtype='f').reshape(24,32).T.copy()).double()[:,:,None]
        kt=(prior[:,:,:,None]*diff).sum(1)
        vt=(att*prior).sum(1)[:,:,None]*torch.from_numpy(err.reshape(64,n,-1)[32:])
        loss=torch.cat([kt,vt]).numpy().reshape(err.shape)
        loss[:32*n,0]=loss[:,1:].max()*10+1.
        prefix=s+w+raw(center)
        packet,used=pack(x,name,info,loss,len(prefix),center)
        yield name,prefix+packet,len(prefix)+used
def restore(buf):
    center=bf(buf[102912:119296]).reshape(64,128)
    return decode(buf[119296:],119296,center)
restore.side=102912
if __name__=='__main__':
    import run,sys
    run.run(sys.argv[1],'robust',sys.argv[2:],encode,restore)
