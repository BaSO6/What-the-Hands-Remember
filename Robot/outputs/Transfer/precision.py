"""Diagnostic only. Replay real BF16 reads and test the effect of last-block rounding."""
import sys,time,torch
from pathlib import Path
import measures as M
from scipy.special import softmax
from scipy.spatial.distance import cdist
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent/'Storage';M.here=D/'dev'
sys.path.insert(0,str(S))
import evaluate as ev
from robust import restore
@torch.no_grad()
def run():
    start=time.time();b=ev.Block()
    o=b.block.self_attn.o_proj
    cc=[]
    def hook(module,inputs):cc.append(inputs[0].view(32,128).cpu())
    tap=o.register_forward_pre_hook(hook)
    params=[x.weight.float() for x in (o,b.block.post_attention_layernorm,b.block.mlp.gate_proj,b.block.mlp.up_proj,b.block.mlp.down_proj,b.norm,b.head)]
    def after(X,O):
        A,B,C,E,F,G,H=params
        def norm(x,w):return x*torch.rsqrt(x.square().mean(1,keepdim=True)+1.e-6)*w
        z=X+O@A.T
        y=norm(z,B)
        v=z+(torch.nn.functional.silu(y@C.T)*(y@E.T))@F.T
        return norm(v,G)@H.T
    import hashlib
    assert b.norm.variance_epsilon==b.block.post_attention_layernorm.variance_epsilon==1.e-6
    methods=['raw','fisher','transfer','phys','equal']
    for stage in ('dev','fresh'):
        M.here=D/stage
        for f in sorted((M.here/'stress').glob('*.npz')):
            w=f.stem;z=np.load(f);TT=z['T'];T=list(map(tuple,TT.tolist()))
            b.bind(w,Path('work/g7/beam' if stage=='dev' else 'work/g8/panel'))
            keep={t[:i] for t in T for i in range(7)}
            nodes=[t for t in b.sc.nodes if t in keep]
            idx={t:i for i,t in enumerate(nodes)}
            X=b.inputs[[b.sc.lookup[t]-1 for t in nodes[1:]]].reshape(-1,4096).float()
            dest=Path('work/g9/precision')/stage/w;dest.mkdir(exist_ok=True,parents=True)
            def record(data,name,L):
                greedy=()
                while greedy in idx:greedy+=(int(L[idx[greedy]].argmax()),)
                pr=softmax(L,axis=1)
                r=[]
                for t in T:
                    g=pr[idx[t[:6]]]
                    r.append([pr[idx[t[:j]],t[j]] for j in range(6)]+[g[31809:].sum() if t[6]>=31809 else g[:31809].sum()])
                data[name+'_cond']=np.array(r);data[name]=np.prod(r,axis=1)
                data[name+'_greedy']=np.array(greedy)
            values=[dict(T=TT) for _ in range(3)]
            checks=[]
            for kind in methods:
                path=Path('work/g8' if kind in ['fisher','phys'] else 'work/g9')/stage/'stress'/w
                cache=b.prompt if kind=='raw' else restore((path/(kind+'.bin')).read_bytes()).view(b.shape).to(b.dev)
                cc.clear()
                L=torch.stack([b.sc.logits[0]]+[b.run(t,cache) for t in nodes[1:]])
                if kind=='raw':assert torch.equal(L,b.sc.logits[[b.sc.lookup[t] for t in nodes]])
                else:assert torch.equal(L,torch.load(path/(kind+'.pt'),map_location='cpu',weights_only=True).double())
                O=torch.stack(cc).float()
                A=after(X,O.view(-1,4096).to(b.dev)).cpu()
                all_logits=torch.cat([L[:1].float(),A])
                assert all_logits.isfinite().all() and all_logits.dtype==torch.float32
                dump=dest/(kind+'.pt');torch.save(all_logits,dump)
                checks.append(dict(world=w,method=kind,nodes=len(nodes),sha=hashlib.sha256(dump.read_bytes()).hexdigest()))
                record(values[0],kind,all_logits.double().numpy())
                record(values[1],kind,all_logits.bfloat16().double().numpy())
                record(values[2],kind,L.numpy() if kind=='raw' else all_logits.double().numpy())
            for tag,recorded in zip(['fp32','round','cross'],values):
                where=M.here/tag;where.mkdir(exist_ok=True)
                np.savez_compressed(where/(w+'.npz'),**recorded)
            M.save(D/'results'/'precision'/stage/(w+'.csv'),checks)
            print(stage,w,len(nodes),round(time.time()-start,1))
    tap.remove()
if __name__=='__main__':run()
