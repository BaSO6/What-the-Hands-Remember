"""Packet code for a fixed known layout. Reconstruct only from actual integer bytes and stored metadata."""
import torch
def pack(x,b):
    flat=x.reshape(-1,8).to(torch.int64)
    if b==8:return x.to(torch.uint8).contiguous()
    if b==4:return (flat[:,::2] | flat[:,1::2]<<4).byte()
    if b==2:return (flat[:,::4] | flat[:,1::4]<<2 | flat[:,2::4]<<4 | flat[:,3::4]<<6).byte()
    a=torch.arange(8,device=x.device)*b
    z=(flat<<a).sum(-1)
    return (z[:,None]>>(8*torch.arange(b,device=x.device))).byte()
def unpack(code,b,shape):
    if b==8:return code.reshape(shape)
    if b==4:return torch.stack((code&15,code>>4),-1).reshape(shape)
    if b==2:return torch.stack([code>>(i*b)&3 for i in range(4)],-1).reshape(shape)
    z=(code.long()<<(8*torch.arange(b,device=code.device))).sum(-1)
    return ((z[:,None]>>(torch.arange(8,device=code.device)*b))&((1<<b)-1)).reshape(shape).byte()
def quant(x,b,g=32,clip=1.,ref=False,check=False,fit=0):
    if not x.numel():return x,0
    a=x.reshape(-1,g).to(torch.bfloat16 if ref else torch.float32)
    lo,hi=torch.aminmax(a,dim=1,keepdim=True)
    if clip!=1.:
        delta=(hi-lo)*((1-clip)/2);lo=lo+delta;hi=hi-delta
    s=(hi-lo)/((1<<b)-1)
    if not ref:s=s.half();lo=lo.half()
    s=torch.where(s==0,torch.ones_like(s),s)
    scale=s if ref else s.float();mn=lo if ref else lo.float()
    q=((a-mn)/scale).clamp_(0,(1<<b)-1).round_().byte()
    for _ in range(fit):
        u=q.float();mu=u.mean(1,keepdim=True);mx=a.mean(1,keepdim=True)
        du=u-mu
        s=((du*a).sum(1,keepdim=True)/du.square().sum(1,keepdim=True).clamp_min(1.e-8)).clamp_min(1.e-7).half()
        scale=s.float()
        lo=(mx-scale*mu).half();mn=lo.float()
        q=((a-mn)/scale).clamp_(0,(1<<b)-1).round_().byte()
    buf=pack(q,b)
    u=unpack(buf,b,q.shape)
    if check:assert torch.equal(q,u)
    y=(u.to(scale.dtype)*scale+mn).to(x.dtype).reshape(x.shape)
    return y,buf.numel()+s.numel()*s.element_size()+lo.numel()*lo.element_size()
def part(x,which,method,b,check):
    n=x.shape[-2];size=x.numel()*x.element_size()
    if method=='full' or b==16:return x,size
    if method.startswith(('fit','column','mean','wide','focus','response','layer','text','hyfit')):
        v=x[...,1:257,:];t=torch.cat([x[...,:1,:],x[...,257:,:]],-2)
        col=which==0 or method.startswith(('column','mean'))
        g=128 if method.startswith('wide') else 64
        if col:v=v.transpose(-1,-2).contiguous()
        z,c=quant(v,b,g,check=check,fit=0 if method.startswith('column') else 2)
        if col:z=z.transpose(-1,-2)
        bits=min(8,b+(256-8192//g)//(n-256))
        u,d=quant(t,bits,32,check=check,fit=1)
        return torch.cat([u[...,:1,:],z,u[...,1:,:]],-2),c+d
    if method.startswith(('protected','special')):
        # 256 visual tokens at group 64, use savings on BOS/instruction. Total <= (b+1) per coordinate.
        assert n>256
        v=x[...,1:257,:];t=torch.cat([x[...,:1,:],x[...,257:,:]],-2)
        if which==0:v=v.transpose(-1,-2).contiguous()
        z,c=quant(v,b,64,check=check)
        if which==0:z=z.transpose(-1,-2)
        u,d=quant(t,min(8,b+128//(n-256)),32,check=check)
        return torch.cat([u[...,:1,:],z,u[...,1:,:]],-2),c+d
    if method.startswith('kivi'):
        residual=32
        m=n//residual*residual if which==0 else max(0,n-residual)
        p=x[...,:m,:]
        if which==0:p=p.transpose(-1,-2).contiguous()
        out,c=quant(p,b,ref=True,check=check)
        if which==0:out=out.transpose(-1,-2)
        rest=x[...,m:,:].contiguous()
        return torch.cat([out,rest],-2),c+rest.numel()*rest.element_size()
    if method.startswith(('channel','hybrid','trim')) and which==0:
        m=n//32*32
        if method.startswith('hybrid'):m=min(256,m)
        y,c=quant(x[...,:m,:].transpose(-1,-2).contiguous(),b,check=check,clip=.96 if method.startswith('trim') else 1.)
        z,d=quant(x[...,m:,:],b,check=check)
        return torch.cat([y.transpose(-1,-2),z],-2),c+d
    return quant(x,b,check=check,clip=.96 if method.startswith(('clip','trim')) else 1.)
def packet(kv,method,depth=32,check=False,plan=None):
    n=len(kv);start=n-depth
    assert 0<=start<n
    if method=='full':return kv,sum(x.numel()*x.element_size() for pair in kv for x in pair),[0.,0.]
    b=int(method[-1]); out=list(kv[:start]);cost=sum(x.numel()*x.element_size() for pair in out for x in pair)
    mse=[0.,0.]
    if plan is None:plan=[(b,b)]*n
    for i in range(start,n):
        if i>start and plan[i]==plan[i-1]:continue
        j=i+1
        while j<n and plan[j]==plan[i]:j+=1
        pair=[]
        for w in (0,1):
            x=torch.cat([layer[w] for layer in kv[i:j]],0)
            y,c=part(x,w,method,plan[i][w],check);cost+=c
            if check:mse[w]+=(x.float()-y.float()).square().mean().item()*(j-i)/depth
            pair.append(y.chunk(j-i,0))
        out.extend(zip(*pair))
    return tuple(out),cost,mse
