"""One visual V code per token and channel. Only static probe queries from calibration."""
import torch
from key_round import tiles,tokens,fit
from codec import pack,unpack
class ValueUpdate:
    def __init__(self,pr,u,pk,inc,shift,eta):
        self.base=pk;self.orig=torch.cat([p[1]for p in u])[:,:,1:257,:].float()
        self.y=torch.cat([p[1]for p in pk])[:,:,1:257,:].float()
        w=inc.view(32,2,32,128,4)[:,1].reshape(-1).long()+1
        v=tiles(self.orig.bfloat16()).view(-1,64);self.label=w
        self.chunks=[];q=torch.empty_like(v,dtype=torch.uint8)
        lo=torch.empty(len(v),device='cuda',dtype=torch.half);sc=torch.empty_like(lo)
        for b in range(1,9):
            j=torch.where(w==b)[0];self.chunks.append(j)
            a,l,s=fit(v[j],b)
            q[j]=a;lo[j]=l;sc[j]=s
        self.scale=sc;self.lo=(lo.float()+shift.transpose(-1,-2).reshape(-1)*eta).half()
        def expand(x):return tokens(x.view(32,32,128,4,1).expand(-1,-1,-1,-1,64))
        self.codes=tokens(q.view(32,32,128,4,64))
        self.step=expand(sc).float();self.loc=expand(self.lo).float()
        self.mx=expand((1<<w.int())-1).float()
        assert torch.equal(self.y,(self.codes.float()*self.step+self.loc).bfloat16().float())
        a=pr.attn(pk)
        residual=pr.context(a,pk)-pr.out
        self.A=a[:,:,:,1:257].contiguous()
        self.gram=self.A.transpose(-1,-2)@self.A
        self.grad=self.A.transpose(-1,-2)@residual
        self.res=residual
        self.diag=self.gram.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
        self.floor=self.diag.mean(2,keepdim=True).clamp_min(1.e-10)
    def decode(self,code):
        q=tiles(code.byte()).view(-1,64)
        result=torch.empty_like(q,dtype=torch.bfloat16)
        size=0
        for b,j in enumerate(self.chunks,1):
            stream=pack(q[j],b);v=unpack(stream,b,q[j].shape)
            assert torch.equal(v,q[j])
            size+=stream.numel()+len(j)*4
            result[j]=(v.float()*self.scale[j,None].float()+self.lo[j,None].float()).bfloat16()
        assert size==8*int(self.label.sum())+4*len(self.label)
        v=tokens(result.view(32,32,128,4,64))
        old=torch.cat([p[1]for p in self.base])
        y=torch.cat([old[:,:,:1],v,old[:,:,257:]],2)
        return tuple(zip([p[0]for p in self.base],y.split(1)))
    def solve(self,gamma):
        # Optimize per-output-channel reconstruction, plus diagonal shrinkage for unseen queries.
        reg=gamma*(self.diag+.05*self.floor)
        curv=(self.diag+reg).clamp_min(1.e-20)
        q=self.codes.float().contiguous().clone();y=self.y.clone()
        grad=self.grad.clone()
        def metrics():
            e=y-self.orig;z=self.res+self.A@(y-self.y)
            return torch.stack([e.square().sum((1,2,3)),z.square().sum((1,2,3)),(reg*e.square()).sum((1,2,3)),(q!=self.codes).float().sum((1,2,3))],-1)
        before=metrics()
        # Simultaneous updates on independent channels. Sequential updates across visual tokens.
        for j in range(256):
            g=grad[:,:,j]+reg[:,:,j]*(y[:,:,j]-self.orig[:,:,j])
            nxt=torch.minimum((q[:,:,j]-torch.sign(g)).clamp_min_(0),self.mx[:,:,j])
            new_value=(nxt*self.step[:,:,j]+self.loc[:,:,j]).bfloat16().float()
            step=new_value-y[:,:,j]
            ok=step*(2*g+curv[:,:,j]*step)<0
            dx=step*ok
            q[:,:,j]=torch.where(ok,nxt,q[:,:,j])
            y[:,:,j]=torch.where(ok,new_value,y[:,:,j])
            grad.addcmul_(self.gram[:,:,j,:,None],dx[:,:,None,:])
        after=metrics()
        assert torch.isfinite(after).all() and (after[:,1:3].sum(1)<=before[:,1:3].sum(1)*1.0001+1.e-10).all()
        ans=self.decode(q)
        assert torch.equal(torch.cat([p[1] for p in ans])[:,:,1:257,:].float(),y)
        return ans,torch.stack([before,after]).cpu().numpy()
