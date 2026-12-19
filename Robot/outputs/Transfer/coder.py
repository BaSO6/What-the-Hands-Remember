"""No access to evaluation actions or simulator in the codec."""
from packet import bf,raw,capacity,decode,prepare,pack,BITS
import numpy as np,torch
from pathlib import Path
torch.set_num_threads(3)
directory=Path(__file__).resolve().parent/'fit'
def bank(n):
    s=(directory/'q.bin').read_bytes()
    q=torch.from_numpy((np.frombuffer(s,np.int8,offset=1536).reshape(24,32,128)*np.frombuffer(s,np.float16,count=768).reshape(24,32,1).astype('f')))
    t=(torch.arange(24)%6+n).float()
    angles=t[:,None,None]*10000.**(-torch.arange(64)/64.)
    a,b=q.chunk(2,-1)
    c,z=angles.cos(),angles.sin()
    return s,torch.cat((a*c-b*z,b*c+a*z),-1).transpose(0,1)/128**.5
def split(x,info):
    items,err=info;n=x.shape[1]
    s,q=bank(n)
    K,V=x.float().chunk(2,dim=0)
    L=q@K.transpose(1,2); O=L.softmax(-1)@V
    dist=(O.square().sum(2,keepdim=True)+V.square().sum(2)[:,None,:]-2*(O@V.transpose(1,2))).clamp_min_(0)
    L=L.double();a=L.softmax(-1)
    delta=[]
    for _,_,u in items:
        k=u[:32*n].view(32,n,128).float()
        f=a*torch.expm1((q@k.transpose(1,2)).double()-L)
        delta.append((f/(1+f).clamp_min(1e-15)).square()*dist.double())
    delta.append(torch.zeros_like(delta[0]))
    return s,torch.stack(delta,3),a.square()
def encode_all(x,methods):
    x=x.contiguous().view(64,-1,128)
    info=prepare(x);s,diff,att=split(x,info)
    err=info[1];n=x.shape[1]
    for method in methods:
        w=(directory/(method+'.bin')).read_bytes()
        assert len(s+w)==102912
        prior=torch.tensor(np.frombuffer(w,dtype='f').reshape(24,32).T.copy()).double()[:,:,None]
        kt=(prior[:,:,:,None]*diff).sum(1)
        vt=(att*prior).sum(1)[:,:,None]*torch.from_numpy(err.reshape(64,n,-1)[32:])
        loss=torch.cat([kt,vt]).numpy().reshape(err.shape)
        # Avoid 1-bit keys amplifying unseen attention logits.
        loss[:32*n,0]=loss[:,1:].max()*10+1.
        packet,used=pack(x,method,info,loss,len(s+w))
        yield method,s+w+packet,len(s+w)+used
def unpack(buf):
    return decode(buf[102912:],102912)
