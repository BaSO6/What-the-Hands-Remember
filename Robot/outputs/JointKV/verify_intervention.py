"""Independent finite-step check using saved full-vocabulary scores and edit.
--model rebuilds last-layer cache step by step with the actual checkpoint.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'evidence'/'cache'
def rows(p):
    with (ROOT/p).open() as f:return list(csv.DictReader(f))
def dist(logits):
    p=np.exp(logits-np.max(logits,axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)
def read_torch(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=True)
def verify_model():
    import torch
    from stream import step,prep,load_model
    torch.set_num_threads(4)
    _,cfg,mod,_=prep()
    model=load_model(cfg,mod,'cpu').language_model
    layer=model.model.layers[31].to('mps')
    norm=model.model.norm.to('mps')
    head=model.lm_head.to('mps')
    A=read_torch(CACHE/'26_t06_L31.pt')
    L=read_torch(CACHE/'26_t06.pt')
    edit=np.load(CACHE/'edit_bf16.npz')['dz']
    z0=torch.stack(A['prompt'])
    z1=(z0.float()+torch.from_numpy(edit)).bfloat16()
    assert torch.equal(z1.float()-z0.float(),torch.from_numpy(edit))
    print('prompt norms, K and V delta norms',z0.float().double().norm().item(),torch.from_numpy(edit).double().flatten(1).norm(dim=1).tolist())
    z0,z1=z0.to('mps'),z1.to('mps')
    n=z0.shape[-2]
    npz=np.load(ROOT/'g2/rotation/bf16.npz')
    assert L['nodes']==A['nodes']
    known=npz['known']
    expected=npz['edited']
    with torch.no_grad():
        for i,pre in enumerate(npz['prefixes']):
            t=tuple(pre.tolist())
            pair=tuple(z0)
            for j in range(1,6):
                idx=A['nodes'].index(t[:j])
                x=A['inputs'][idx-1:idx].to('mps')
                pos=torch.tensor([n+j-1],device='mps')
                y,c=step(layer,x,pair,pos)
                assert torch.equal(head(norm(y))[0,0].cpu(),L['logits'][idx])
                if j==5:
                    pair_edit=tuple(torch.cat([new,prev[:,:,n:]],dim=2) for new,prev in zip(z1,pair))
                    a,c1=step(layer,x,pair_edit,pos)
                    assert np.array_equal(head(norm(a))[0,0].cpu().double().numpy(),expected[i])
                    # Restore only the prompt; keep the newly appended actual K,V.
                    c1=tuple(torch.cat([base,prev[:,:,n:]],dim=2) for base,prev in zip(z0,c1))
                    assert all(torch.equal(k,v) for k,v in zip(c1,c))
                    for r in known:
                        idx7=A['nodes'].index(t+(int(r),))
                        a7,_=step(layer,A['inputs'][idx7-1:idx7].to('mps'),c1,torch.tensor([n+5],device='mps'))
                        assert torch.equal(head(norm(a7))[0,0].cpu(),L['logits'][idx7])
                pair=c
            print('verified base b2:b6, edited b6, restored full cache, 6 complete b7 logit vectors',t)

def check(name):
    data=np.load(ROOT/('g2/rotation/'+name+'.npz'))
    labels={(int(r['id']),int(r['ms'])):int(r['mug']) for r in rows('high/physics.csv')}
    seq={tuple(int(r[k]) for k in 'x y z rx ry rz g'.split()):int(r['id']) for r in rows('high/design.csv')}
    ref=read_torch(CACHE/'26_t06.pt')
    logit={k:v for k,v in zip(ref['nodes'],ref['logits'].float().numpy().astype(float))}
    summary,=[v for v in rows('g2/rotation/selected.csv') if v['precision']==name]
    T=[tuple(map(int,r)) for r in data['prefixes']]
    baseline=data['baseline']
    edited=data['edited']
    greedy=()
    for _ in range(7):greedy+=(int(np.argmax(logit[greedy])),)
    assert greedy[:5] not in T and seq[greedy]==12
    signed=np.zeros(255)
    gs=0.;known=np.zeros(5);rest=[]
    all_delta=[]
    for i,t in enumerate(T):
        if name=='bf16':assert np.array_equal(baseline[i],logit[t])
        w=np.prod([dist(logit[t[:j]])[k] for j,k in enumerate(t)])
        delta=w*(dist(edited[i])-dist(baseline[i]))
        signed+=np.bincount(np.clip(31999-np.arange(32064),0,254),weights=delta,minlength=255)
        all_delta.append(delta)
        assert abs(delta.sum())<1e-15
        for k,v in enumerate(delta):
            if t+(k,) not in logit:
                rest.append(v)
                continue
            q=dist(logit[t+(k,)])
            for g,a in [(31744,q[:31809].sum()),(31872,q[31809:].sum())]:
                ix=seq[t+(k,g)]
                if g==31744:gs+=a*v
                known+=a*v*np.array([labels[ix,ms] for ms in range(50,251,50)])
    lo=sum(x for x in rest if x<0)
    hi=sum(x for x in rest if x>0)
    g_max=max(abs(gs+lo),abs(gs+hi));rz_tv=abs(signed).sum()/2
    assert abs(g_max-float(summary['g_tv_upper']))<1e-14
    assert abs(rz_tv-float(summary['rz_tv']))<1e-14
    values=[]
    for j,x in enumerate(known):
        ms=50+50*j
        assert abs(x-float(summary['known'+str(ms)]))<1e-14
        # Any bounded additive [0,1] contact can move by at most sum of marginal TVs.
        excess=max(0,x+lo,-x-hi)-rz_tv-g_max
        values.append(dict(precision=name,ms=ms,lower=x+lo,upper=x+hi,
                     TV_Rz=rz_tv,TV_g_cap=g_max,total_cap=rz_tv+g_max,
                     min_abs_beyond_additive=max(0.,excess),greedy=seq[greedy]))
    print(name,'gate prob',sum(data['W']),'greedy',greedy,'dRz TV',rz_tv,'dg TV cap',g_max)
    print('contact intervals',[(r['lower'],r['upper']) for r in values])
    return values

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',action='store_true')
    ap.add_argument('--save',type=Path)
    args=ap.parse_args()
    assert __debug__
    if args.model:verify_model()
    records=check('bf16')+check('fp32')
    if args.save:
        with args.save.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
