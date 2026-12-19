"""Features in this package are sufficient for all training. Full weights only for replay."""
import os,sys
from pathlib import Path
os.environ['WS']=str(Path(__file__).resolve().parent/'features')
from followup import *
D.update(read('design/facts_c.json'))
for k,v in load_file(str(W/'cache_c.safetensors')).items():
    if k in ('scale','head'):assert torch.equal(C[k],v.double())
    else:C[k]=v.double()
for line in (R/'plan.sha256').read_text().splitlines():
    z,path=line.split('  ');assert sha(R/path)==z
splits=dict(A='test',B='new',C='fresh')
def data(tag):return Panel(splits[tag])
def h4():
    h=torch.tensor([[1.,1.],[1.,-1.]])
    return torch.kron(h,h)/2
def stock(d,seed,p,method='adam',rotate=False,steps=(16,)):
    a,b=init(seed)
    if rotate:a=(h4()@a).detach().requires_grad_(True)
    if method=='adam':
        opt=torch.optim.AdamW([a,b],lr=lr,betas=(b1,b2),eps=eps,weight_decay=wd,foreach=False,fused=False)
    elif method=='sgd':opt=torch.optim.SGD([a,b],lr=lr,weight_decay=wd,foreach=False,fused=False)
    out={}
    for s in range(1,max(steps)+1):
        opt.zero_grad(set_to_none=True)
        d.obj((a,b),p).backward()
        opt.step()
        if s in steps:out[s]=(a.detach().clone(),b.detach().clone())
    return out
def frame(tag,seed,i,**kw):
    row={'panel':tag,'seed':seed,'k':i,'j':np.arange(32)}
    for k,x in kw.items():row[k]=x.detach().numpy() if torch.is_tensor(x) else x
    return pd.DataFrame(row)
def measure(pair,pan,ab):
    return scores(pair,ab,2)-scores(pan.ctl,ab,2).mean(0)
def ctr(pan,i):
    d=Design(pan,i,1)
    return (d.k[0]-d.a[0]).flatten(0,1)
def perturbed(pan,i,tag):
    """D rows are 10 paired source-anchor differences. Replace projected part with
    a fresh orthogonal unit vector. Matched sham rotates only the complement."""
    x,h=pan.probe
    c=pan.ctl[0].mean(0)
    q=(x-c).flatten(0,1)
    U=torch.linalg.qr(ctr(pan,i).T).Q
    p=(q@U)@U.T
    z=q-p
    r=p.norm(dim=1,keepdim=True);t=z.norm(dim=1,keepdim=True)
    noise=torch.randn(q.shape,generator=torch.Generator().manual_seed(14851+100*ord(tag)+i))
    noise-=noise@U@U.T
    noise-=z*(noise*z).sum(1,keepdim=True)/t.square()
    e=F.normalize(noise,dim=1)
    co=1-(r/t).square()
    assert float(co.min())>=-1
    null=z+r*e
    sham=p+co*z+torch.sqrt(1-co.square())*t*e
    neg=z-p
    err=max((null@U).abs().max(),((sham-q)@U).abs().max(),((neg+q)@U).abs().max(),
        ((null-q).norm(dim=1)-(sham-q).norm(dim=1)).abs().max(),
        *((a.norm(dim=1)-q.norm(dim=1)).abs().max() for a in (null,neg,sham)))
    assert err<1e-10
    return {k:((u.view_as(x)+c) if k!='intact' else x,h) for k,u in
        dict(intact=q,zero=null,sham=sham,reflect=neg,half=q/2).items()},float(err)
def gradient(pan,d,seed,dp):
    a,b=init(seed)
    return torch.autograd.grad(-d.obj((a,b),dp),b)[0].flatten()
def gradients(pan,seed):
    a,b=init(seed)
    return torch.stack([grad_rows(y,b) for y in pan.measure((a,b))])
