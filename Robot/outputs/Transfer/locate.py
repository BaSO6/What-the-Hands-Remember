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
    a=np.load(D/'fit/attention.npz')['fisher'].reshape(4,6,32)
    weights=a[:,0,:];weights=(weights/weights.sum(1,keepdims=True)).mean(0)
    out=[];sums=[]
    by={(r['stage'],r['world'],r['method']):float(r['ed']) for r in M.read(D/'results/single.csv') if r['step']=='y'}
    for stage in ('dev','fresh'):
        M.here=D/stage
        for f in sorted((M.here/'stress').glob('*.npz')):
            w=f.stem;z=np.load(f);TT=z['T'];T=list(map(tuple,TT.tolist()))
            b.bind(w,Path('work/g7/beam' if stage=='dev' else 'work/g8/panel'))
            keep={t[:i] for t in T for i in range(7)}
            nodes=[t for t in b.sc.nodes if t in keep]
            Y=[t for t in nodes if len(t)==1]
            p=z['raw']/z['raw'].sum()
            distances=[cdist(x,x) for _,x,_,_ in M.observations(w,'total',TT)]
            def energy(v):return np.mean([M.quad(v,d) for d in distances])
            idx=[Y.index(t[:1]) for t in T]
            mass=np.bincount(idx,weights=p,minlength=len(Y))[:,None]
            def normprob(L):
                r=softmax(L,axis=1)[idx,TT[:,1]]/z['raw_cond'][:,1]*p
                return r/r.sum()
            X=b.inputs[[b.sc.lookup[t]-1 for t in Y]].reshape(-1,4096).float()
            for kind in ('raw','fisher','transfer'):
                path=Path('work/g8' if kind=='fisher' else 'work/g9')/stage/'stress'/w
                cache=b.prompt if kind=='raw' else restore((path/(kind+'.bin')).read_bytes()).view(b.shape).to(b.dev)
                cc.clear()
                L=torch.stack([b.run(t,cache) for t in Y])
                if kind=='raw':assert torch.equal(L,b.sc.logits[[b.sc.lookup[t] for t in Y]])
                else:assert torch.equal(L,torch.load(path/(kind+'.pt'),map_location='cpu',weights_only=True).double()[[nodes.index(t) for t in Y]])
                O=torch.stack(cc).float()
                A=after(X,O.view(-1,4096).to(b.dev)).cpu().double().numpy()
                L=L.double().numpy()
                if kind=='raw':
                    O0=O;L0=L;A0=A
                    np.testing.assert_allclose(normprob(L0),p,atol=1e-12,rtol=1e-11)
                    continue
                delta=(O-O0).square().sum(-1).numpy()
                v=L-L0
                lp=v-np.sum(softmax(L0,axis=1)*v,axis=1,keepdims=True)
                response=lp[idx,TT[:,1]]
                ed=energy(normprob(L)-p)
                assert abs(ed-by[stage,w,kind])<1.e-10
                out.append(dict(stage=stage,world=w,method=kind,actual_read=float(np.sum(delta*mass*weights)),
                                uniform_read=float(np.sum(delta*mass/32)),smooth=energy(normprob(L0+(A-A0))-p),
                                linear=energy(p*(response-np.dot(p,response))),actual=ed))
            print(stage,w,len(Y),round(time.time()-start,1))
        for key in ['actual_read','uniform_read','smooth','linear','actual']:
            def vec(k,z):return np.array([r[z] for r in out if r['stage']==stage and r['method']==k])
            x,y=[vec(k,key) for k in ['transfer','fisher']]
            u,v=[vec(k,'actual') for k in ['transfer','fisher']]
            sums.append(dict(stage=stage,metric=key,n=len(x),transfer=x.mean(),fisher=y.mean(),ratio=x.mean()/y.mean(),wins=sum(x<y),matches=sum(np.sign(x-y)==np.sign(u-v))))
            print(sums[-1])
        M.save(D/'results/y_real.csv',out);M.save(D/'results/y_real_summary.csv',sums)
    tap.remove()
if __name__=='__main__':run()
