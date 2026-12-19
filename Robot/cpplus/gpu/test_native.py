"""Interface tests only: tiny synthetic decoder. No scientific data or scores."""
from native import *
from types import SimpleNamespace as NS
from torch import nn
class Attn(nn.Module):
    def forward(self,h,position_ids=None,attention_mask=None,cache_position=None):
        w=h[:,None]
        self.k=w if self.k is None else torch.cat([self.k,w],2)
        return h,None,(self.k,self.k)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=NS(layers=[NS(self_attn=Attn()) for i in range(24)],embed_tokens=nn.Embedding(10,4),norm=nn.LayerNorm(4))
    def forward(self,inputs_embeds=None,input_ids=None,attention_mask=None):
        x=inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
        out=[None]*24
        for i in LAYERS:
            mod=self.model.layers[i].self_attn
            t=mod.k.shape[2] if mod.k is not None else 0
            out[i]=mod(x,position_ids=torch.arange(t,t+x.shape[1])[None])[2]
        a=self.model.norm(x);p=torch.zeros(1,1,10);p[0,0,1]=1
        return NS(logits=p,past_key_values=out)
class Stub:
    def __init__(self):self.model=NS(projector=nn.Identity(),language_model=Model());self.wrong=False
    @torch.inference_mode()
    def predict(self,*args):
        lm=self.model.language_model
        for i in LAYERS:lm.model.layers[i].self_attn.k=None
        emb=lm.model.embed_tokens(torch.tensor([[2,3,4]]));vis=self.model.projector(torch.ones(1,4,4))
        lm(inputs_embeds=torch.cat([emb[:,:1],vis,emb[:,1:]],1))
        for i in range(6):lm(input_ids=torch.tensor([[2 if self.wrong and i==2 else 1]]))
        return dict(tokens=[1]*7,raw=np.zeros(7),action=np.zeros(7))
p=Stub();v,A=cap(p,None,None);w,B=cap(p,None,None);exact(A,B)
assert A['consumed_indices'].tolist()==list(range(7,13))
B['l23_v']=B['l23_v'].clone();B['l23_v'][0,0,0,0]+=2
try:exact(A,B)
except AssertionError:pass
else:raise AssertionError('repeat difference not caught')
p.wrong=True
try:cap(p,None,None)
except AssertionError:pass
else:raise AssertionError('invalid consumed token accepted')
assert all(not p.model.language_model.model.layers[i].self_attn._forward_hooks for i in LAYERS)
print('Synthetic interface tests only: matches, corrupted V, wrong consumed token, cleanup passed. Zero OpenVLA calls.')
