from panel import *
from bank import bank
from check_platform import compare
from collections import defaultdict
import numpy as np
E=np.load(R/'phys/endpoints.npy')
true=json.loads(Path('key.json').read_text())
@lru_cache(None)
def first_costs(abc,t):
    rr=trees(abc,t)
    # For optimal completion, retain possible continuations separate by first camera.
    # Construct from the child subtrees to avoid pruning a root that another camera dominates.
    val=[]
    for v in range(5):
        gs=split(ROOT,v)
        paths=[]
        for paths0 in product(*(trees(abc,t,g)for g in gs.values())):
            row=[0]*16
            for g,c in zip(gs.values(),paths0):
                for i in g:row[i]=v+1+7*c[i]
            paths.append(row)
        paths=np.array(paths)
        val.append((paths,np.stack([risk(z)for z in paths])))
    return val
def run(m):
    log=bank(PATH/(m+'.jsonl'))
    prompts=json.loads((PATH/(m+'.json')).read_text())
    active=np.load(R/'results'/(m+'.npz'))['data']
    rows=[]
    for b,(j,y,abc,t,q)in enumerate(selected(m)):
        points=[]
        for n in (0,1):
            score=np.array(scores(log[prompts[2*b+n]]))
            if n:score=score[::-1]
            points.append((score-score.mean())/max(.25,score.std()))
        v=int(np.mean(points,axis=0).argmax())
        idx,ts,qs,ks,ds,probs=experiment(j)
        i=idx[y];k=ks[y];d=ds[y]
        w,s0=decode(mem[2*i:2*i+2])
        old=sum(int(x)<<z for z,x in enumerate(s0))
        target=action(k^old,perm(w,true[qs[y]][0]),t)//2
        law=probs[y][BITS^old]
        paths,costs=first_costs(abc,t)[v]
        prompt=paths[np.round(costs@q,11).argmin()]
        full=active[j,0,y,3:]
        assert risk(full)@q<=risk(prompt)@q+1e-10
        r=[]
        for path in (full,prompt):
            def obtain(v):return tuple(int(x) for x in a[i,k,v,d] if x!=9)
            ac,tr,_=execute(path,abc,t,obtain)
            r.extend([ac,len(tr),risk(path)@law,int(E[i,k,ac,target]),tr[0][0]])
        rows.append(r)
    x=np.array(rows).reshape(96,8,10)
    y=x.mean((0,1))
    assert (x[:,:,0]==x[:,:,5]).all()
    rng=np.random.default_rng(42039)
    weight=np.stack([rng.multinomial(12,np.ones(12)/12,10000)for _ in range(8)],2).reshape(10000,96)
    def save(n):return dict(ours=y[n],prompt=y[n+5],saving=100*(1-y[n]/y[n+5]),ci95=np.percentile(100*(1-(weight@x[:,:,n].mean(1))/(weight@x[:,:,n+5].mean(1))),[2.5,97.5]).tolist())
    return dict(n=len(rows),first_disagree=int((x[:,:,4]!=x[:,:,9]).sum()),action_disagree=0,success=y[3],actual=save(1),expected=save(2))
if __name__=='__main__':
    d={m:run(m)for m in T};print(d)
    path=PATH/'report.json'
    if '--verify'in sys.argv:assert compare(json.loads(path.read_text()),d)<1e-9
    else:
        with path.open('x')as f:json.dump(d,f,indent=1)
