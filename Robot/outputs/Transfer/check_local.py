"""Audit complete logits and packets from the original Robot workspace."""
from pathlib import Path
import sys, time, json,hashlib,torch,numpy as np
from measures import save
from packet import raw,decode,capacity
import robust,coder
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;W=Path('work/g9')
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
sys.path.insert(0,str(D.parent/'Storage'))
from codec import decode as decode_g7
def check(stage,trial,w):
    folder=D/stage/trial
    z=np.load(folder/(w+'.npz'))
    path=W/stage/trial/w
    src=Path('work/g8/panel') if stage=='fresh' else Path('work/g7/beam')
    panel=load(src/(w+'_L31.pt'))
    T=[tuple(t) for t in z['T'].tolist()]
    keep={t[:j] for t in T for j in range(7)}
    index={t:i for i,t in enumerate(t for t in panel['nodes'] if t in keep)}
    assert len(index)==len(keep)
    x=torch.stack(panel['prompt']).reshape(64,-1,128)
    digest=sha(raw(x))
    rows=[]
    for item in json.loads((folder/(w+'.json')).read_text()):
        k=item['method'];n=item['n'];assert digest==item['src']
        if k!='raw':
            buf=(path/(k+'.bin')).read_bytes()
            assert sha(buf)==item['packet'] and item['used']<=len(buf)==capacity(n)==item['total']
            if k.startswith('out_'):y=decode_g7(buf[199680:],199680)
            elif trial=='compact':y=coder.unpack(buf)
            else:y=robust.restore(buf)
            assert sha(raw(y))==item['restored']
        f=path/(k+'.pt')
        assert sha(f.read_bytes())==item['logits']
        L=load(f).double().numpy()
        assert L.shape==(len(index),32064)
        values=np.exp(L-L.max(1,keepdims=True))
        probs=values/values.sum(1,keepdims=True)
        obs=[]
        for t in T:
            a=probs[index[t[:6]]]
            obs.append([probs[index[t[:j]],t[j]] for j in range(6)]+[a[31809:].sum() if t[6]>31808 else a[:31809].sum()])
        np.testing.assert_allclose(obs,z[k+'_cond'],rtol=1.e-11,atol=0)
        greedy=()
        while greedy in index:greedy=greedy+(int(L[index[greedy]].argmax()),)
        assert tuple(z[k+'_greedy'])==greedy
        err=np.max(np.abs(np.prod(obs,axis=1)/z[k]-1))
        assert err<1.e-11
        rows.append(dict(stage=stage,trial=trial,world=w,method=k,nodes=len(index),error=err,total=item.get('total',0)))
    return rows
if __name__=='__main__':
    for spec in sys.argv[1:]:
        stage,trial=spec.split('/')
        folder=D/stage/trial
        names=sorted(f.stem for f in (D/stage/'design').glob('*.json'))
        assert len(names)==(26 if stage=='dev' else 18)
        table=[]
        for w in names:
            while not (folder/(w+'.json')).exists():time.sleep(2)
            table.extend(check(stage,trial,w))
        save(D/'results'/stage/trial/'audit.csv',table)
        print(stage,trial,len(table),sum(r['nodes'] for r in table),max(r['error'] for r in table))
