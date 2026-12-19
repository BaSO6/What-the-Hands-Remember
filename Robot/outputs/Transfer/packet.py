"""Fixed-length buffers. Rank-32 bases optional; mixed precision buffers self contained."""
from pathlib import Path
import torch,numpy as np
from functools import lru_cache
here=Path(__file__).resolve().parent
BITS=np.array([1,2,3,4,5,6,7,8,16],int)
COST=np.where(BITS==16,256,2+16*BITS)+1
def capacity(n):return 64*(128+n*32)*2
def raw(x):return x.contiguous().view(torch.uint16).numpy().tobytes()
def bf(buf):return torch.from_numpy(np.frombuffer(buf,dtype=np.uint16).copy()).view(torch.bfloat16)
@lru_cache(None)
def basis(kind):
    return torch.from_numpy(np.load(here/'fit/bases.npz')[kind]).double()
def pack_projection(x,kind):
    a=x.double()
    mean=a.mean(1,keepdim=True).bfloat16()
    coef=((a-mean.double())@basis(kind)).bfloat16()
    packet=raw(mean)+raw(coef)
    assert len(packet)==capacity(x.shape[1])
    return packet
def decode_projection(packet,kind):
    n=(len(packet)-16384)//4096
    a=bf(packet)
    mean=a[:8192].double().view(64,1,128)
    return (a[8192:].double().view(64,n,32)@basis(kind).transpose(1,2)+mean).bfloat16()
def summary_prior(w):
    # Preserve per-head relative weight within visual area but share it across patches.
    # Align the first and last six text positions. Remaining text uses a common average.
    assert w.shape[1]==294
    return np.concatenate([w[:,:1],w[:,1:257].mean(1,keepdims=True),w[:,257:263],
                       w[:,263:-6].mean(1,keepdims=True),w[:,-6:]],axis=1).astype(np.float32)
def fit_priors():
    a=np.load(here/'fit/risks.npz')
    for k in ['fisher','phys','pose','hit','rot']:
        summary_prior(a[k]).tofile(here/'fit'/(k+'.bin'))
def risk(kind,n):
    if kind=='mse':return np.ones((64,n))
    prior=np.fromfile(here/'fit'/(kind+'.bin'),dtype='f').reshape(64,15).astype(float)
    return np.repeat(prior,[1,256]+[1]*6+[n-269]+[1]*6,axis=1)
def quant(x,k):
    # Symmetric mid-rise quantization with fitted FP16 scale per vector.
    high=2**(k-1)
    peak=x.abs().amax(1,keepdim=True).clamp_min(1e-6)
    def enc(s):
        return (x/s).floor().clamp_(-high,high-1)+.5
    s=peak/(high-.5)
    for _ in range(4):
        y=enc(s)
        s=((x*y).sum(1,keepdim=True)/y.square().sum(1,keepdim=True)).clamp_min_(1e-7)
    s=s.half()
    y=enc(s.float())
    v=(s.float()*y).bfloat16()
    return ((y+high-.5).byte(),s,v)
def prepare(x):
    mat=x.reshape(-1,128).float()
    items=[quant(mat,int(b)) for b in BITS[:-1]]
    err=np.stack([(u.float()-mat).double().square().sum(1).numpy() for _,_,u in items]+[np.zeros(len(mat))],axis=1)
    return items,err
def assign(cost,w,budget):
    d=cost*w.reshape(-1,1)
    hi=d.max()+1e-24;lo=0.
    assert budget>=len(d)*min(COST)
    for j in range(57):
        a=(lo+hi)/2
        i=(d+a*COST).argmin(axis=1)
        if COST[i].sum()>budget:lo=a
        else:hi=a
    select=(d+hi*COST).argmin(axis=1)
    assert COST[select].sum()<=budget
    return select
def pack(x,kind,info,weighted_error=None,reserve=0,offset=None):
    items,err=info
    n=x.shape[1];cap=capacity(n)-reserve
    if weighted_error is None:policy=assign(err,risk(kind,n),cap)
    else:policy=assign(weighted_error,np.ones(len(err)),cap)
    buf=bytearray(policy.astype('uint8').tobytes())
    reference=torch.empty_like(x).reshape(-1,128)
    for j,k in enumerate(BITS):
        ii=np.flatnonzero(policy==j)
        if not len(ii):continue
        if k==16:
            val=x.reshape(-1,128)[ii]
            buf.extend(raw(val));reference[ii]=val
        else:
            code,s,u=items[j]
            buf.extend(s[ii].numpy().tobytes())
            a=code[ii].numpy()
            for b in range(k):buf.extend(np.packbits((a>>b)&1).tobytes())
            reference[ii]=u[ii]
    used=len(buf)
    assert used==int(COST[policy].sum())<=cap
    buf.extend(bytes(cap-used))
    packet=bytes(buf)
    assert torch.equal(reference.view(x.shape),decode(packet,reserve,offset))
    return packet,used
def decode(packet,reserve=0,offset=None):
    n=(len(packet)+reserve-16384)//4096
    assert capacity(n)==len(packet)+reserve
    idx=n*64
    z=torch.empty((idx,128),dtype=torch.bfloat16)
    choices=np.frombuffer(packet,'uint8',count=idx)
    assert choices.max()<len(BITS)
    for j,k in enumerate(BITS):
        ii=np.flatnonzero(choices==j);m=len(ii)
        if not m:continue
        if k==16:
            z[ii]=bf(packet[idx:idx+256*m]).view(m,128);idx+=256*m
        else:
            sc=np.frombuffer(packet,'float16',count=m,offset=idx).astype('f').reshape(m,1)
            idx+=2*m
            code=np.zeros((m,128),dtype=np.uint8)
            for b in range(k):
                code|=np.unpackbits(np.frombuffer(packet,'uint8',count=m*16,offset=idx)).reshape(m,128)<<b
                idx+=16*m
            v=torch.from_numpy(sc)*(torch.from_numpy(code).float()-int(2**(k-1))+.5)
            if offset is not None:v+=offset[ii//n].float()
            z[ii]=v.bfloat16()
    assert not any(packet[idx:])
    return z.view(64,n,128)
if __name__=='__main__':fit_priors()
