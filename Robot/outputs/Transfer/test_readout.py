import torch
from readout import FloatTail
from types import SimpleNamespace
def test():
    torch.manual_seed(629)
    def mat(m,n):
        return torch.nn.Linear(m,n,bias=False,dtype=torch.bfloat16)
    def norm():
        return SimpleNamespace(variance_epsilon=1e-6,weight=torch.rand(32,dtype=torch.bfloat16))
    g,u,d=mat(32,96),mat(32,96),mat(96,32)
    a,n,m,h=mat(32,32),norm(),norm(),mat(32,44)
    b=SimpleNamespace(self_attn=SimpleNamespace(o_proj=a),post_attention_layernorm=n,
                      mlp=SimpleNamespace(gate_proj=g,up_proj=u,down_proj=d))
    f=FloatTail(b,m,h)
    for shape in [(1,1,32),(23,32)]:
        x,o=[torch.randn(shape,dtype=torch.bfloat16) for _ in range(2)]
        def unit(x,w):return torch.nn.functional.rms_norm(x,(32,),w.weight.float(),1.e-6)
        z=x.float()+a.float()(o.float())
        y=unit(z,n)
        r=z+d.float()(torch.nn.functional.silu(g.float()(y))*u.float()(y))
        torch.testing.assert_close(f(x,o),h.float()(unit(r,m)),rtol=1.e-5,atol=1.e-6)
    print('FloatTail verified with RMSNorm, SwiGLU and two input shapes')
if __name__=='__main__':test()
