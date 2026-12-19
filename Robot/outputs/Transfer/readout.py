"""Experimental final-block tail used after a BF16 attention read.

Only for Llama-like RMSNorm/SwiGLU without biases. The caller provides the pre-
attention residual and attention result immediately before o_proj. Reuse the
module across prefixes. There is no access to an uncompressed model's logits.
"""
import torch
class FloatTail(torch.nn.Module):
    def __init__(self,block,norm,lm_head):
        super().__init__()
        if norm.variance_epsilon!=1e-6 or block.post_attention_layernorm.variance_epsilon!=1e-6:
            raise ValueError('This experiment assumes RMSNorm epsilon 1e-6')
        mods=(block.self_attn.o_proj,block.post_attention_layernorm,block.mlp.gate_proj,
              block.mlp.up_proj,block.mlp.down_proj,norm,lm_head)
        for k,m in zip('ABCEFGH',mods):
            if getattr(m,'bias',None) is not None:raise ValueError('Bias not supported')
            self.register_buffer(k,m.weight.detach().float(),persistent=False)
    @torch.no_grad()
    def forward(self,residual,attention):
        if residual.shape!=attention.shape or residual.shape[-1]!=self.A.shape[0]:
            raise ValueError('Expected matching shapes ending in model width')
        shape=residual.shape[:-1]
        x=residual.reshape(-1,residual.shape[-1]).float()
        o=attention.reshape_as(x).float()
        def unit(x,w):
            return x*torch.rsqrt(x.square().mean(1,keepdim=True)+1.e-6)*w
        z=x+o@self.A.T
        y=unit(z,self.B)
        v=z+(torch.nn.functional.silu(y@self.C.T)*(y@self.E.T))@self.F.T
        return (unit(v,self.G)@self.H.T).view(*shape,-1)
