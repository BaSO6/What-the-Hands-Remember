"""Conditional geometry diagnostic, main phase only. No test performance in pick()."""
from pathlib import Path
import os,sys,hashlib,json
from itertools import permutations
from functools import lru_cache
BASE=Path(__file__).resolve().parent;os.chdir(BASE.parent)
sys.path.insert(0,str(BASE.parent/'run'))
from environment import MEM,calibration,conditions,preferred,vec,roles,mixture,np
RATE=.5
menu=json.loads(Path('tables/menu.json').read_text())
dev=calibration()
assert np.array_equal(dev,json.loads(Path('tables/dev_counts.json').read_text()))
@lru_cache(None)
def arg(Z,t):
    counts=np.zeros(6)
    for i,w in Z:counts[preferred(t,vec(i))]+=w
    return float(counts.max()),int(np.argmax(counts))
def rate(h):
    p=h/h.sum(-1,keepdims=True).clip(min=1)
    return .5*np.log1p(2*p/RATE**2).sum(-1)
def mcr(x,y):
    # y shape [repetitions,n]. Group histograms over conditional actions.
    totals=np.bincount(x,minlength=2)
    hist=np.zeros((len(y),6,2),int)
    np.add.at(hist,(np.arange(len(y))[:,None],y,x[None,:]),1)
    return rate(totals)-(rate(hist)*hist.sum(-1)).sum(-1)/len(x)
def effective(p):
    vals=p[p>1e-12]
    if not len(vals):return 0.
    vals=vals/vals.sum()
    return float(np.exp(-np.sum(vals*np.log(vals))))
def choose(v):return int(np.argmax(np.round(v,11)))
@lru_cache(None)
def pick(z,t):
    n=sum(u for i,u in z)
    val,a=arg(z,t)
    if val==n:return None
    J=tuple(j for j in range(3)if len(set(vec(i)[j]for i,w in z))>1)
    x=np.repeat(np.array([vec(i)for i,w in z]),[w for i,w in z],axis=0)
    label=np.repeat(np.array([preferred(t,vec(i))for i,w in z]),[w for i,w in z])
    seed=int(hashlib.sha256(repr((z,t)).encode()).hexdigest()[:12],16)
    rng=np.random.default_rng(seed)
    Y=np.stack([label]+[rng.permutation(label)for _ in range(64)])
    rows=[];actions=[];delta=[]
    for j in J:
        X=np.eye(2)[x[:,j]]
        raw=X.T@X/n
        U=X-X.mean(0)
        s=np.linalg.eigvalsh(U.T@U/n)
        mc=mcr(x[:,j],Y)
        arms=[tuple((i,k)for i,k in z if vec(i)[j]==b)for b in (0,1)]
        gains,act=zip(*(arg(arm,t)for arm in arms))
        actions.append(act)
        conflict=sum(w*u for i,w in z for k,u in z if i<k and vec(i)[j]!=vec(k)[j] and preferred(t,vec(i))!=preferred(t,vec(k)))/n**2
        delta.append((sum(gains)-val)/n)
        rows.append([s[-1],effective(s),effective(np.linalg.eigvalsh(raw)),*mc,conflict,delta[-1]])
    scores=np.array(rows).T
    names=['pca','erank','rawrank','mcr']+['perm']*64+['cut','voi']
    dist={'first':np.eye(len(J))[0],'random':np.ones(len(J))/len(J)}
    for name,vals in zip(names,scores):
        v=np.eye(len(J))[choose(vals)]
        if name=='perm':dist[name]=dist.get(name,0)+v/64
        else:dist[name]=v
    dist['wrongID']=np.roll(dist['mcr'],1)
    assert all(np.isclose(d.sum(),1)for d in dist.values())
    return J,np.array(actions),dist,np.array(delta),scores
def make():
    # Freeze all choices using the development transitions and the declared rule family.
    unique=set()
    for i in range(8):
        for abc in permutations(range(3)):
            z=conditions([[0,1,2]],vec(i),abc,'queue',dev)
            for t in range(4):unique.add((z,t))
    allp=[pick(z,t) for z,t in unique]
    options=[p for p in allp if p and len(p[0])==2]
    assert (len(allp),sum(bool(p) for p in allp),len(options))==(136,84,42)
    for a,b,n in [('mcr','cut',0),('mcr','voi',0),('pca','rawrank',0),('erank','first',0),
                  ('mcr','pca',15),('mcr','first',12)]:
        assert sum(not np.array_equal(p[2][a],p[2][b]) for p in options)==n
    assert all(not np.isclose(p[-1][3,0],p[-1][3,1]) for p in options)
    print('136 distinct supports and tasks, 84 ask, 42 have a choice. No MCR/cut/VOI disagreement.')
    E=np.load('phys/endpoints.npy')
    X=np.load('phys/sensors.npy')
    world=np.array([vec(i)for i in range(8)])
    keys=['blind','first','random','pca','erank','rawrank','mcr','perm','wrongID','cut','voi','posthoc']
    shape=(256,24,4)
    Y=np.zeros((*shape,len(keys)))
    A=np.zeros_like(Y);P=np.zeros_like(Y)
    count=np.zeros(shape,int)
    MC=np.zeros((*shape,3))
    corr=np.zeros((*shape,3))
    for h,(w,old)in enumerate(MEM):
        wt=np.array(mixture(w,old,'queue'))
        for abc in permutations(range(3)):
            rs=[r for r,rule in enumerate(menu)if roles(w,rule)==abc]
            if not rs:continue
            z=conditions(w,old,abc,'queue',dev)
            signs=(X[h][:,abc]>0).astype(int)
            for t in range(4):
                target=np.array([preferred(t,s)for s in signs]);cup=np.take(abc,target//2)
                a=arg(z,t)[1]
                base=E[h,np.arange(8),2*abc[a//2]+a%2,cup]@wt
                hit=(target==a)@wt
                Y[h,rs,t,:]=base;A[h,rs,t,:]=hit
                active=pick(z,t)
                if active is None:continue
                J,acts,dist,delta,scores=active
                count[h,rs,t]=len(J)
                dirs=acts[np.arange(len(J))[None,:],signs[:,J]]
                global_act=2*np.take(abc,dirs//2)+dirs%2
                measured=wt@E[h,np.arange(8)[:,None],global_act,cup[:,None]]
                acc=wt@(dirs==target[:,None])
                for k,key in enumerate(keys[1:],1):
                    probs=dist[key]if key!='posthoc'else np.eye(len(J))[choose(measured)]
                    Y[h,rs,t,k]=measured@probs
                    A[h,rs,t,k]=acc@probs
                    P[h,rs,t,k]=delta@probs
                for k,p in enumerate([dist['mcr'],dist['perm'],dist['random']]):MC[h,rs,t,k]=scores[3]@p
                if len(J)>1:
                    ix=np.argsort(np.round(scores[3],11),kind='stable')
                    corr[h,rs,t]=(scores[3,ix[-1]]-scores[3,ix[0]],delta[ix[-1]]-delta[ix[0]],measured[ix[-1]]-measured[ix[0]])
    assert np.all(Y>=0)
    res={};rng=np.random.default_rng(203841)
    H=rng.multinomial(192,np.ones(192)/192,10000)/192
    R=rng.multinomial(24,np.ones(24)/24,10000)/24
    F=lambda x:round(float(x),7)
    for name,I in [('dev',slice(0,64)),('test',slice(64,256))]:
        rows={};g=count[I]>0;m=count[I]>1
        for k,key in enumerate(keys):
            y=Y[I,...,k];base=Y[I,...,0]
            rows[key]=dict(success=F(y.mean()),action=F(A[I,...,k].mean()),cost=F(g.mean())if k else 0.,
                gain_pp=F(100*(y-base).mean()),gain_multi_pp=F(100*(y-base)[m].mean()),expected_action_gain_pp=F(P[I,...,k].mean()*100),
                by_task=np.round(y.mean((0,1)),7).tolist())
        item=dict(rows=rows,n=int(g.size),n_observe=int(g.sum()),n_choice=int(m.sum()),
                  mcr_selected_mcr_perm_random=list(map(F,MC[I][m].mean(0))),
                  high_vs_low_MCR_delta=list(map(F,corr[I][m].mean(0))))
        if name=='test':
            compare={}
            for x,y in [('mcr','wrongID'),('mcr','perm'),('mcr','pca'),('mcr','random'),('voi','mcr'),('cut','mcr'),('voi','cut'),('posthoc','voi')]:
                d=100*(Y[I,...,keys.index(x)]-Y[I,...,keys.index(y)]).mean(-1)
                val=((H@d)*R).sum(1)
                compare[x+'-'+y]=dict(pp=F(d.mean()),ci=list(map(F,np.percentile(val,[2.5,97.5]))))
            item['compare']=compare
        res[name]=item
    return res
if __name__=='__main__':
    data=make();path=BASE/'results.json'
    from check_platform import compare
    if '--verify'in sys.argv:assert compare(json.loads(path.read_text()),data)<1e-10
    else:
        with path.open('x')as f:json.dump(data,f,indent=1)
    print(data['test']['compare'])
    print('checks complete')
