"""Extra encoders for the later-frame experiment. No action grid or oracle input to coding."""
from readout import offset,torch,laws,forward,Tail
names=['F','direct','max','N','mean','logp','mid2','risk','FP16','FP16max','sqrt16','exp16','risk16','native_copy','exp_exact','denseBF','peak16']
def dense(f):
    v=f.topk(32,-1).values
    peak=v[...,:1]
    p=v.softmax(-1).unsqueeze(-2)
    # Include the prior shift. Cover a full BF16 bin at each of ten exponents.
    rows=[offset(f)]
    grid=torch.arange(64,device=f.device,dtype=f.dtype)/64.
    a=torch.arange(-8,2,device=f.device,dtype=f.dtype)
    tile=((1+grid)*torch.exp2(a[:,None])).flatten()
    rows.append(peak-tile)
    rows.append(peak-(peak-v[...,1:2])*tile)
    shifts=torch.cat(rows,-1)
    z=v.unsqueeze(-2)-shifts.unsqueeze(-1)
    e=z.bfloat16().float()-z
    cost=((e-(p*e).sum(-1,keepdim=True)).square()*p).sum(-1)
    s=shifts.gather(-1,cost.argmin(-1,keepdim=True))
    return (f-s).bfloat16()
def integer(f):
    # One scale can be omitted since the recovered unnormalized probabilities are renormalized.
    w=f.topk(32,-1).values
    top=w[...,:1]
    a=((w-top)*.5).exp()
    g=(65535-torch.arange(512,device=f.device,dtype=f.dtype)*31)
    q=(g[:,None]*a.unsqueeze(-2)).round()/g[:,None]
    # Minimize TV on the leading probabilities. No per-row scale is decoded.
    h=q.square();h/=h.sum(-1,keepdim=True)
    loss=abs(h-w.softmax(-1).unsqueeze(-2)).sum(-1)
    step=g[loss.argmin(-1,keepdim=True)]
    z=(((f-top)*.5).exp()*step).round().int().short()
    return z
def score(lm,tail,kv,root,seq,cut):
    layer=lm.model.layers[-1]
    state={}
    def save(k):
        def cb(m,args):state[k]=args[0]
        return cb
    hooks=[layer.register_forward_pre_hook(save('res')),layer.self_attn.o_proj.register_forward_pre_hook(save('read'))]
    try:n=forward(lm,kv,seq)
    finally:
        for h in hooks:h.remove()
    f=tail.apply(state['res'],state['read'])
    assert torch.equal(n,n.bfloat16().float())
    from readout import read,paths
    assert paths==names[:-3]
    from numpy import concatenate
    scores=read(f,n,root,seq,cut)
    bf=dense(f);integer_codes=integer(f)
    assert bf.numel()==integer_codes.numel()==f.numel() and bf.element_size()==integer_codes.element_size()==2
    decoded=((integer_codes.int() & 65535).double().clamp_min(1.e-25).log())*2
    fixed=(((f-f.amax(-1,keepdim=True))*.5).exp()*65535).round().int().short()
    exact=((fixed.int() & 65535).double().clamp_min(1.e-25).log())*2
    end=torch.stack([laws(x,root,seq,cut)for x in (exact,bf,decoded)])
    assert end.isfinite().all() and end.sum(-1).max()<=1+1.e-8
    return concatenate((scores,end.cpu().numpy()),axis=0),state['read']
