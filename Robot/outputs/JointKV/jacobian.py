"""Frozen last decoder block. Differentiate original post-RoPE prompt K,V."""
import gc
from stream import *
from scores import Scores,savecsv
from nullspace import project,marginal_matrix
import math,csv
from scipy.special import expit
from unittest.mock import patch

_sdpa=torch.nn.functional.scaled_dot_product_attention
def inference_value_sdpa(q,k,v,*args,**kwargs):
    # MPS may dispatch a different kernel if inputs require grad. Retain
    # inference SDPA values and the VJP from PyTorch differentiable SDPA.
    with torch.no_grad():
        exact=_sdpa(q.detach(),k.detach(),v.detach(),*args,**kwargs)
    tracked=_sdpa(q,k,v,*args,**kwargs)
    return exact+(tracked-tracked.detach())

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

class Block:
    def __init__(self,dev='mps'):
        _,cfg,mod,_=prep()
        m=load_model(cfg,mod,'cpu')
        lm=m.language_model
        self.block=lm.model.layers[31].to(dev)
        self.norm=lm.model.norm.to(dev)
        self.head=lm.lm_head.to(dev)
        self.dev=dev
        self.prec=torch.bfloat16
        del lm,m
        gc.collect()
    def upcast(self):
        self.prec=torch.float32
        for m in (self.block,self.norm,self.head):m.float()
    def bind(self,name,path):
        self.sc=Scores(path/(name+'.pt'))
        data=torch.load(path/(name+'_L31.pt'),map_location='cpu',weights_only=True)
        require(data['nodes']==self.sc.nodes,'nodes')
        self.prompt=torch.stack(data['prompt']).to(self.dev,self.prec)
        self.shape=self.prompt.shape
        self.n=self.shape[3]
        self.inputs=data['inputs'].to(self.dev,self.prec)
        self.suffix=data['suffix'].to(self.dev,self.prec)
        self.err=0.
        self.ncheck=0
    def run(self,t,z=None):
        if z is None:z=self.prompt
        k=len(t)
        idx=self.sc.lookup
        j=idx[t]-1
        require(1<=k<=6 and j>=0,'edit after prefill')
        x=self.inputs[j:j+1]
        if k>1:
            prev=torch.stack([self.suffix[idx[t[:i]]-1] for i in range(1,k)])
            pair=tuple(torch.cat([s,h.transpose(0,1).unsqueeze(0)],dim=2) for s,h in zip(z,prev.unbind(1)))
        else:pair=tuple(z)
        y,_=step(self.block,x,pair,torch.tensor([self.n+k-1],device=self.dev))
        logits=self.head(self.norm(y))[0,0].float().cpu().double()
        return logits
    def backward(self,t,fn):
        z=self.prompt.detach().requires_grad_(True)
        with patch.object(torch.nn.functional,"scaled_dot_product_attention",inference_value_sdpa):
            logits=self.run(t,z)
        diff=(logits.detach()-self.sc.logits[self.sc.lookup[t]]).abs().max().item()
        self.ncheck+=1
        self.err=max(diff,self.err)
        if self.prec==torch.bfloat16:require(diff==0,(t,diff))
        loss=fn(logits)
        grad,=torch.autograd.grad(loss,z)
        return loss.item(),grad.detach().cpu()
    def edit(self,u,t):
        z=self.prompt
        dz=torch.from_numpy(u.reshape(self.shape)).to(z.device,torch.float32)
        new=(z.float()+float(t)*dz).to(self.prec)
        flat=(new.float()-z.float()).cpu().numpy().reshape(-1).astype(float)
        return new,float(np.linalg.norm(flat)),float(np.einsum("i,i->",u,flat))

def odds(logits):
    return torch.logsumexp(logits[31809:],0)-torch.logsumexp(logits[:31809],0)

def logplus(logits):
    return torch.logsumexp(logits[31809:],0)-torch.logsumexp(logits,0)

if __name__=='__main__':
    torch.set_num_threads(4)
    b=Block()
    b.bind('26_t06',STORE/'strict4')
    t=tuple(b.sc.input['token_ids'])
    for prec in range(2):
        for j in [6,4,3]:
            v,g=b.backward(t[:j],odds if j==6 else lambda L:L.log_softmax(0)[t[j]])
            print(b.prec,j,v,b.err,g.shape,g.float().flatten(1).norm(dim=1))
        b.upcast()
