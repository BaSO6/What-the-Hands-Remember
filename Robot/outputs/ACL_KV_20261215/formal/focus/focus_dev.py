"""Frozen-public baseline check on a disjoint procedural development set, after selection by first-frame KL."""
from audit import *
from tile_fit import source,p
from tile_test import encode
from tile import Priors
from equal import compress
from codec import quant
from summary import events,norm
import rate
dest=Path("formal/focus/development");dest.mkdir(exist_ok=True)
labels=['KIVI3','KVQuant3','KVTuner3','RateQuant3','KFirst3','WF3','Correct3']
def kfirst(u,rot):
    # 3-bit K and 2-bit V at 64 elements per affine pair of 16-bit parameters.
    v=rate.split(u);out=torch.empty_like(v);total=0
    keys=(torch.arange(len(v),device=v.device)//32)%2
    for side in [0,1]:
        out[keys==side],c=quant(v[keys==side],3-side,g=64,fit=1,check=True)
        total+=c
    return rate.undo(out,rot),total
def main(s):
    setup(s);e0.seed_all(7);pol=e0.Policy();lm=pol.model.language_model;prior=Priors(s)
    for t,i in itertools.product(range(10),[2,3]):
        target=dest/f'{s}_{t}_{i}.npz'
        if target.exists():continue
        kv,u,rot,seq,root,cut,uid=source(pol,s,t,i)
        with np.load(p/'dev'/'motion'/uid)as d:
            assert np.array_equal(d['seq'],seq.cpu().numpy());xyz=d['x']
        with np.load(p/'tuning'/uid)as d:old=dict(d)
        prior.current(lm,kv)
        score=lambda x:laws(forward(lm,x,seq),root,seq,cut).cpu().numpy()
        base=score(kv);full=64*4096*2*kv[0][0].shape[2]
        assert np.array_equal(base,old['base'][3])
        probs=[];paid=[]
        for m in labels:
            if m=='RateQuant3':alt,c=rate.packet(u,rot,s,3)
            elif m=='KFirst3':alt,c=kfirst(u,rot)
            elif m=='Correct3':alt,c,_=encode(prior,u,rot,'WF_100_3',True)
            else:alt,c,_=compress(m,kv,u,rot,s,True)
            val=score(alt)
            assert 16*c==3*full
            if m in ['WF3','Correct3']:
                key={'WF3':'WF_0_3','Correct3':'WF_100_3'}[m]
                assert np.array_equal(val,old['probs'][old['labels'].tolist().index(key),3])
            probs.append(val);paid.append(c);del alt
        x,q=events(np.stack([base,*probs]))
        kl=(x[0]*np.log(x[0].clip(1.e-100)/x[1:].clip(1.e-100))).sum(-1)
        err=norm(xyz,q[1:]-q[0])
        assert np.isfinite(kl).all() and np.isfinite(err).all()
        tmp=target.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,labels=labels,p=probs,base=base,full=full,cost=paid,kl=kl,err=err,seq=seq.cpu().numpy())
        tmp.replace(target);print('verified',s,t,i,flush=True)
if __name__=='__main__':main(sys.argv[1])
