"""Read-only evaluation following freeze. Inputs to the policy are kept behind a camera callback."""
from pathlib import Path
import sys,itertools,json,hashlib,numpy as np
sys.path.insert(0,'certificate')
from language import perm,M
from control import *
from perception import CAMERAS,read,decode_rgb,label,MEM
from seal import stream,sha
from bank import scores
from bellman import opt
assert sha(Path('key.json'))=='ac5efc9c756f5fa5eb7fcd076867c6677913e32a86f85b770d90bbeb91220a4d'
for name,h0 in json.loads(Path('decision.lock').read_text()).items():assert sha(Path(name))==h0
key=np.array(json.loads(Path('key.json').read_text()))
assert np.array_equal(np.bincount(key[:,0]),np.full(24,2))
hist=stream(Path('tables/memory.bin'))[64:]
A=np.load('results/readouts.npz')['a']
E=np.load('phys/endpoints.npy')[64:]
old=np.array([sum(int(x)<<k for k,x in enumerate(o))for w,o in hist])
sc=np.arange(len(old))[:,None,None,None,None]
mask=np.arange(8)[None,None,None,:,None]
rig=np.array([1,2])[None,None,None,None,:]
state=old[:,None,None,None,None]^mask
def roles(rs):
    return np.array([[PERMS.index(perm(w,r))for r in rs] for w,o in hist])
F=np.array([[[action(i,abc,t)for i in range(8)]for t in range(4)]for abc in PERMS],int)
task=np.arange(4)[None,None,:,None,None]
target=F[roles(key[:,0])[:,:,None,None,None],task,state]//2
def distributions():
    m=np.arange(8)
    k=np.array([bin(i).count('1')for i in m])
    queue=np.zeros((192,8))
    for j,(w,o) in enumerate(hist):
        for n,p in enumerate([.5,.3,.2]):
            queue[j,sum(int(o[x])<<x for x in w[0][:n])]+=p
    d={'uniform':np.ones(8)/8,'none':(k==0)*1.,'one':(k==1)/3,'two':(k==2)/3,'mirror':(k==3)*1.,'queue':queue}
    for p in (.1,.2,.8):d['p'+str(p)]=p**k*(1-p)**(3-k)
    return {n:np.broadcast_to(v,(192,8))[:,None,None,:,None]/2 for n,v in d.items()}
D=distributions()
def imageaudit():
    # Check all images first. Cache by actual evidence rather than by latent state.
    count={}
    for v,d in CAMERAS:
        correct=0
        for i in range(64,256):
            for k in range(8):
                y=label(i,k,v,d)
                correct+=int(tuple(A[i-64,k,v,d,:len(y)])==y)
        count[f'{v}_{d}']=correct
    return count
def native(m):
    f=Path('results')/m/'rgb.jsonl'
    codes=[(0,0),(-1,-1),(1,1),(-1,0),(0,-1),(1,0),(0,1)]
    raw={}
    for text in f.read_text().splitlines():
        rec=json.loads(text)
        i,k,v,d=rec['id']
        y=label(i,k,v,d)
        guess=np.argmax(scores(rec))
        b=(int(guess),) if v<3 else codes[guess]
        raw[i,k,v,d]=(int(y==b),int(rec['output'].strip()in('AB'if v<3 else 'ABCDEFG') and bool(rec['output'].strip())))
    assert len(raw)==2688
    out={}
    for phase,r in [('dev',range(16)),('held',range(64,96))]:
        for qual,local in [('local',True),('pair',False)]:
            u=[q for (i,k,v,d),q in raw.items()if i in r and (v<3)==local]
            out[phase+qual]=dict(n=len(u),correct=sum(x[0]for x in u),unconstrained_format=sum(x[1]for x in u))
    return out
def sensory(z):
    # z is an integer index into a cache of all six hypothetical camera responses.
    # Only the requested response crosses to the controller.
    def ask(v):return z[v]
    return ask
def obsbank(mode):
    ans=[];cache={}
    for i in range(192):
        for k in range(8):
            for d in (1,2):
                row=tuple(tuple(int(x)for x in A[i,k,v,0 if v<3 or mode=='center' else 3-d if mode=='opposed' and v==4 else d] if x!=9) for v in range(6))
                ans.append(cache.setdefault(row,len(cache)))
    return np.array(ans).reshape(192,8,2),list(cache)
O={mode:obsbank(mode) for mode in ('main','opposed','center')}
def rollout(m,methods):
    data=json.loads(Path('results',m,'frozen.json').read_text())
    ps=roles(data['fit']);raw=roles(data['raw'])
    out={}
    for method in methods:
        mode=method if method in ('opposed','center')else 'main'
        alg='ours' if method in ('wide','raw')else method
        ix,rows=O[mode];wide=method=='wide'
        recall=8 if method=='memory'else 1
        tab=np.zeros((recall,6,4,len(rows),3),dtype=int)
        for (j,a,t,l)in np.ndindex(tab.shape[:-1]):
            dest,path=read_policy(PERMS[a],t,alg,data['table'],sensory(rows[l]),wide,s(j))
            assert len(set(path))==len(path)
            tab[j,a,t,l]=(dest,len(path),path[0]if path else -1)
        pr=raw if method=='raw'else ps
        key0=(old%recall)[:,None,None,None,None],pr[:,:,None,None,None],task,ix[:,None,None,:,:]
        a,n,c=tab[key0].transpose(5,0,1,2,3,4)
        wins=E[sc,mask,a,target]
        changes=a!=F[pr[:,:,None,None,None],task,state]
        out[method]=(wins,n,changes,c)
    return out,ps,dict(raw_correct=int((data['raw']==key[:,0]).sum()),fit_correct=int((data['fit']==key[:,0]).sum()),native=native(m))
rng=np.random.default_rng(261219)
bh=rng.multinomial(192,np.ones(192)/192,10000)/192
bq=rng.multinomial(24,np.ones(24)/24,10000)/24
def boot(x):
    r=x.mean(-1)
    by=np.stack([r[:,key[:,0]==j].mean(1)for j in range(24)],1)
    return (bh@by*bq).sum(1)
def ci(x):return np.percentile(x,[2.5,97.5]).tolist()
def dims(x,d):return (x*D[d]).sum((-1,-2))
def compare(a,b,dist='uniform'):
    p,q,x,y=map(lambda u:dims(u,dist),[a[0],b[0],a[1],b[1]])
    net=100*(p-q)
    r=100*(1-x.mean()/y.mean())
    return dict(pp=net.mean(),pp_ci=ci(boot(net)),save=r,save_ci=ci(100*(1-boot(x)/boot(y))),diff_frames=(x-y).mean(),individual_success_disagreements=int((a[0]!=b[0]).sum()))
def model(m):
    names=SIMPLE+['llm0','llm1','llm2','llm','simple','ours','memory','wide','independent','raw','opposed','center']
    methods,ps,out=rollout(m,names)
    out.update(main={},shift={},cmp={},conditional={})
    for method,(wins,n,z,f)in methods.items():
        ref=methods['short'][0]
        out['main'][method]=dict(success=wins.mean(),frames=n.mean(),diff_action=z.mean(),per_task=n.mean((0,1,3,4)).tolist(),dist=np.bincount(n.ravel(),minlength=6).astype(int).tolist(),first_pair=(f>=3).mean(),cost_mistakes=int((wins!=ref).sum()))
        out['cmp'][method]=compare(methods['ours'],methods[method])
    for wide in [False,True]:
        bounds=np.array([[opt(a,t,wide)for t in range(4)]for a in PERMS])[ps]
        current=methods['wide' if wide else 'ours'][1].mean((-1,-2))
        out['conditional'][str(wide)]=dict(opt=bounds.mean(),actual=current.mean(),larger=int((current>bounds).sum()),smaller=int((current<bounds).sum()))
    for d in D:
        subset=['ours','memory','gini','llm','simple','short','stop','independent','wide']
        rates={k:dims(methods[k][1],d).mean()for k in subset}
        out['shift'][d]=dict(rates=rates,success=dims(methods['memory'][0],d).mean(),memory_gini=compare(methods['memory'],methods['gini'],d),memory_prompt=compare(methods['memory'],methods['llm'],d),memory_simple=compare(methods['memory'],methods['simple'],d))
    return out
if __name__=='__main__':
    r=dict(visual=imageaudit())
    for m in ['gemma','qwen']:
        a=r[m]=model(m)
        print(m,a['raw_correct'],a['fit_correct'],a['native'],a['conditional'],flush=True)
        for name,vals in a['main'].items():print(name,*[round(vals[q],6)for q in ('success','frames','diff_action')])
        for k in ['llm','short','simple','gini','independent']:print(k,a['cmp'][k])
        for k,v in a['shift'].items():print(k,round(v['memory_gini']['save'],4),round(v['memory_prompt']['save'],4),round(v['memory_simple']['save'],4))
    p=Path('results/outcome.json')
    if '--verify'in sys.argv:
        from check_platform import compare as err
        assert err(json.loads(p.read_text()),r)<1e-9
    else:
        with p.open('x') as f:json.dump(r,f,indent=1)
