"""Pre-decision candidate queries for external memory. Gated on a validated
replay receipt; online KV evidence is a different experiment."""
import torch,hashlib,json
from torch import nn
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked_window(root,world,end,layer,part,history):
    assert history in [1,2,4,8] and layer in (15,23) and part in ('vision','prompt','actions','all')
    root=Path(root);meta=json.loads((root/'receipt.json').read_text())
    assert meta['status']=='EXACT_REPLAY_ATTENTION_PATH' and meta['calls']==960 and meta['native_closed_loop'] is False
    assert meta['manifest_sha']==sha(root/'checks.jsonl') and meta['origin_sha']==sha(root/'origin.json')
    recs=[json.loads(q) for q in (root/'checks.jsonl').read_text().splitlines()]
    assert len(recs)==320 and all(r['exact'] for r in recs)
    rows=[r for r in recs if r['world']==world]
    assert [r['tick'] for r in rows]==list(range(end-7,end+1))
    seq=[]
    for r in rows[-history:]:
        file=root/r['file'];assert sha(file)==r['sha']
        a=torch.load(file,map_location='cpu',weights_only=True)
        t={'vision':a['visual_indices'],'actions':a['consumed_indices'],'prompt':a['text_indices'],'all':torch.arange(r['cache_length'])}[part]
        k,v=[a[f'l{layer}_{u}'][0,:,t,:].float() for u in ('k','v')]
        assert k.shape==v.shape and k.shape[1]==len(t)
        seq.append((k,v))
    return tuple(torch.stack([q[j] for q in seq]) for j in (0,1))
class Query(nn.Module):
    """One learned query per action, head and age. Channels B,steps,heads,tokens,width.
    The comparison candidates include NOOP in slot zero. Mode paired uses
    the same K/V and a difference taken after attention, not before it."""
    def __init__(self,state_dim,action_dim,heads,width,hidden=32):
        super().__init__();self.h=heads;self.d=width
        self.map=nn.Sequential(nn.Linear(state_dim+action_dim,hidden),nn.Tanh(),nn.Linear(hidden,heads*width))
        self.age=nn.Parameter(torch.zeros(8,heads,width))
    def forward(self,s,actions,k,v,mode='candidate',mask=None):
        B,L,H,P,D=k.shape
        assert H==self.h and D==self.d and L<=8 and actions.shape[1]==7 and k.shape==v.shape
        assert mode in ('shared','candidate','paired','scene_plus')
        q=self.map(torch.cat((s[:,None].expand(-1,7,-1),actions),-1)).reshape(B,7,H,D)
        attended=q[:,:,None]+self.age[None,None,-L:]
        weights=torch.einsum('bclhd,blhpd->bchlp',attended,k)/D**.5
        if mask is not None:
            assert mask.shape==(B,L,P) and mask.flatten(1).any(-1).all()
            weights=weights.masked_fill(~mask[:,None,None],-torch.inf)
        p=weights.flatten(-2).softmax(-1).reshape_as(weights)
        x=torch.einsum('bchlp,blhpd->bchd',p,v).flatten(-2)
        x0=x[:,[0]].expand_as(x)
        return {'shared':x0,'candidate':x,'paired':x-x0,'scene_plus':torch.cat([x0,x],-1)}[mode]
if __name__=='__main__':
    torch.manual_seed(41)
    # Check algebra only. No terminal outcomes or model-derived tensors.
    r=Query(16,7,2,8);s=torch.randn(2,16);a=torch.randn(2,7,7);k=torch.randn(2,8,2,6,8);v=torch.randn_like(k)
    x=r(s,a,k,v);diff=r(s,a,k,v,'paired')
    assert torch.equal(diff,x-x[:,[0]]) and (diff[:,0]==0).all()
    assert torch.allclose(r(s,a,k,v,'shared'),x[:,[0]].expand_as(x))
    assert torch.allclose(r(s,a,k,v,'scene_plus')[:,:,16:],x)
    order=torch.tensor([0,3,2,1,5,6,4]);assert torch.allclose(diff[:,order],r(s,a[:,order],k,v,'paired'))
    diff.square().sum().backward();assert all(torch.isfinite(p.grad).all() for p in r.parameters())
    print('Synthetic shape, candidate permutation, paired subtraction, gradients passed. No empirical KV claims.')
