from run_online import *
from seal import stream
from check_platform import compare
from bank import scores
import csv
key=json.loads(Path('key.json').read_text())
E=np.load(R/'phys/endpoints.npy')
history=stream(R/'results/memory.bin')
assert E.shape==(256,8,6,3)
full0=np.array([sum(int(x)<<j for j,x in enumerate(o))for _,o in history])
# Exact comparison of all RGB codes, decisions, and costs at the actually reached leaf.
def vision():
    errors=np.zeros(5,int);n=np.zeros(5,int)
    for i,k,v in np.ndindex(256,8,5):
        for y in range(1 if v<3 else 2):
            mask=full0[i]^k
            ideal=obs(mask+8*int(y==0),v)
            n[v]+=1
            errors[v]+=int(ideal!=tuple(a[i,k,v,y,:len(ideal)]))
    return dict(count=n.tolist(),errors=errors.tolist())
def expected(m,j,data):
    ix,ts,qs,k,dr,p=experiment(j)
    old=full0[ix]
    x=p[np.arange(256)[:,None],BITS[None,:]^old[:,None]]
    s0=old^k
    orig=s0+8*(dr==0)
    true=np.array([action(z,perm(history[i][0],key[q][0]),t)for z,i,q,t in zip(s0,ix,qs,ts)])
    abc=[perm(history[i][0],T[m]['fit'][q])for i,q in zip(ix,qs)]
    ref=np.array([action(z,abc0,t) for z,abc0,t in zip(s0,abc,ts)])
    wins=E[ix[None,:],k[None,:],data[:,:,0],true[None,:]//2]
    route=data[:,:,3:]
    plan=route[:,np.arange(256),orig]
    lengths0=sum((route>=7**b).astype(int)for b in range(5))
    rates=(lengths0[:,:,:8]+lengths0[:,:,8:])*.5
    mean=(rates*x[None,:,:]).sum(-1)
    # The oracle is assigned the true distribution only after the policy was locked.
    potential=[front(r,t)[1]for r,t in zip(abc,ts)]
    bound=np.array([(L@law).min()for L,law in zip(potential,x)])
    assert np.all(mean>=bound[None,:]-1e-10)
    change=np.array([int(len(L)>1) for L in potential])
    return np.stack((wins,data[:,:,1],mean,mean-bound,(data[:,:,0]!=ref[None,:]),plan!=data[:,:,2])),change,bound
rng=np.random.default_rng(263815)
bt=np.stack([rng.multinomial(12,np.ones(12)/12,10000)for _ in range(8)],2).reshape(10000,96)
def pairs(a,b,subset):
    v1=(a*subset).sum(1);v2=(b*subset).sum(1)
    ratio=100*(1-(bt@v1)/(bt@v2))
    return dict(save_pct=100*(1-v1.sum()/v2.sum()),CI95=np.percentile(ratio,[2.5,97.5]).tolist(),frames=(v2-v1).sum()/subset.sum())
def score(m):
    a=np.load(R/'results'/(m+'.npz'))['data']
    rows,b,limit=map(np.stack,zip(*(expected(m,j,z)for j,z in enumerate(a))))
    wins,count,ex,gap,errors,inconsistent=rows.transpose(1,2,0,3)
    blocks={}
    for title,filt in [('all',np.ones_like(b)),('sensitive',b),('invariant',1-b),('first32',np.broadcast_to(np.arange(256)<32,b.shape)),('last128',np.broadcast_to(np.arange(256)>=128,b.shape))]:
        sub=lambda a:float((a*filt).sum()/filt.sum())
        comp={}
        for r,name in enumerate(ALGS):
            comp[name]=dict(success=sub(wins[r]),actual=sub(count[r]),expected=sub(ex[r]),regret=sub(gap[r]),
               action_mismatches=int((errors[r]*filt).sum()),path_mismatches=int((inconsistent[r]*filt).sum()),
               actual_saving=pairs(count[0],count[r],filt),expected_saving=pairs(ex[0],ex[r],filt))
        blocks[title]=dict(rounds=int(filt.sum()),limit=sub(limit),methods=comp)
    by_family={}
    for n,title in enumerate(FAMILIES):
        by_family[title]=dict(oracle=limit[n::8].mean(),success=wins[0,n::8].mean(),means={name:ex[i,n::8].mean() for i,name in enumerate(ALGS)})
    return dict(blocks=blocks,family=by_family,identical_actions=bool(errors.sum()==0),flips=int(np.sum((a[:,0,:,0]!=a[:,1,:,0]))),
                distinct_plans=int((a[:,0,:,2]!=a[:,1,:,2]).sum()),mistakes_changed=int((wins!=wins[0:1]).sum()))
if __name__=='__main__':
    r={'images':vision()}
    print(r)
    for m in T:
        d=r[m]=score(m)
        for tag in ('all','sensitive'):
            g=d['blocks'][tag]
            print(m,tag,g['limit'],g['rounds'],d['identical_actions'],d['distinct_plans'])
            for name,stat in g['methods'].items():
                print(name,*(round(stat[k],6)for k in ['success','actual','expected','regret']),*(round(stat[k]['save_pct'],4)for k in ['actual_saving','expected_saving']),[round(x,3)for x in stat['expected_saving']['CI95']])
    path=R/'results/report.json'
    if '--verify'in sys.argv:assert compare(json.loads(path.read_text()),r)<1e-9
    else:
        with path.open('x')as f:json.dump(r,f,indent=1)
        with (R/'results/table.csv').open('w')as f:
            w=csv.writer(f)
            w.writerow(['model','set','method','success','observed','expected','oracle','observedSavingPct','low','high','expectedSavingPct','low','high'])
            for m in T:
                for title,u in r[m]['blocks'].items():
                    for n,b in u['methods'].items():
                        w.writerow([m,title,n,b['success'],b['actual'],b['expected'],u['limit'],b['actual_saving']['save_pct'],*b['actual_saving']['CI95'],b['expected_saving']['save_pct'],*b['expected_saving']['CI95']])
