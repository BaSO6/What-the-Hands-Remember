"""Streaming posterior from purchased RGB observations only. No simulator imports or world labels."""
from planning import *
from control import read_policy
from myopic import choose
from language import perm
from seal import decode
from fractions import Fraction
BITS=np.arange(8)
H=np.array([[(-1)**bin(i&j).count('1') for j in BITS]for i in BITS])
def hypotheses():
    # Mixtures symmetric over all masks. Each cyclic block is actually a full XOR orbit.
    rng=np.random.default_rng(87145)
    priors=[np.ones(8)/8]
    for a in (.05,.25,1.,5.):
        priors.extend(rng.dirichlet(np.full(8,a),size=12))
    return np.concatenate([np.asarray(priors)[:,BITS^k] for k in BITS])*.96+.04/8
P=hypotheses()
INIT=np.ones(len(P))/len(P)
class Belief:
    def __init__(self):self.weights=INIT.copy()
    def predict(self):return self.weights@P
    def observe(self,old,w):
        # Each surviving world corresponds to a mask and one of the two camera signs.
        counts=np.bincount([(k&7)^old for k in w],minlength=8)
        lik=P@counts/2
        self.weights*=lik
        self.weights=(1-1/96)*(self.weights/self.weights.sum())+INIT/96
@lru_cache(None)
def front(a,t):
    paths,cost=index(a,t)
    keep=~(np.all(cost[:,None,:]>=cost[None,:,:],2)&np.any(cost[:,None,:]>cost[None,:,:],2)).any(1)
    _,i=np.unique(cost[keep],return_index=True,axis=0)
    L=cost[keep][i]
    c=L@H/8
    assert not np.any(c[:,7])
    return paths[keep][i],L,c[:,:7]
def tree_values(abc,t,p):
    routes,L,coef=front(abc,t)
    moments=p@H[:,:7]
    score=coef@moments
    assert np.max(abs(score-L@p))<1e-10
    return routes,L,score
def fixed_tree(abc,t,name,book,old):
    seq=[]
    for i in ROOT:
        _,row=read_policy(abc,t,name,book,lambda v:obs(i,v),False,s(old))
        seq.append(sum((v+1)*7**j for j,v in enumerate(row)))
    return np.array(seq)
def lengths(path):
    return sum((path>=7**j).astype(int)for j in range(5))
def risk(path):
    n=lengths(path)
    return (n[:8]+n[8:])*.5
def greedy_path(abc,t,p,metric):
    q=p.tolist()*2
    path=np.zeros(16,int)
    def run(w,d):
        if not unresolved(w,abc,t):return
        j=best(w,abc,t,q,metric)
        for i in w:path[i]+=(j+1)*7**d
        for b in split(w,j).values():run(b,d+1)
    run(ROOT,0)
    return path
class Planner:
    def __init__(self,book):
        self.book=book
    @lru_cache(None)
    def fixed(self,abc,t,old,name):
        return fixed_tree(abc,t,name,self.book,old)
    @lru_cache(None)
    def library(self,abc,t,old):
        ii=['short','anchor','stop','voi','gini','cut','memory','llm','simple']
        paths=[self.fixed(abc,t,old,u)for u in ii]
        return np.stack(paths),np.stack([risk(r)for r in paths])
    def plan(self,abc,t,old,belief,name):
        if name in ['uniform','memory','llm','simple','gini','short']:
            return self.fixed(abc,t,old,'ours'if name=='uniform'else name)
        p=belief.predict()[BITS^old]
        if name in ('online_gini','online_stop','online_voi'):
            return greedy_path(abc,t,p,name.split('_')[1])
        if name=='library':
            paths,expenses=self.library(abc,t,old)
            return paths[np.round(expenses@p,11).argmin()]
        if name=='single':
            bits=(BITS[:,None]>>np.arange(3))%2
            marg=p@bits
            p=np.where(bits,marg,1-marg).prod(1)
        paths,_,value=tree_values(abc,t,p)
        return paths[np.round(value,11).argmin()]
def execute(plan,abc,t,ask):
    # The selected tree is followed through the same prefix in indistinguishable worlds.
    w=ROOT;trace=[]
    while unresolved(w,abc,t):
        j=7**len(trace)
        v=int(plan[w[0]]//j%7)-1
        assert 0<=v<5 and all(plan[k]//j%7==v+1 for k in w)
        y=ask(v);trace.append((v,y))
        nxt=split(w,v).get(y,())
        if not nxt:
            # Inconsistent frame. Pay for the local views needed for a correct action.
            from control import short
            known={u:r for u,r in trace if u<3}
            w=tuple(i for i in ROOT if all(obs(i,u)==r for u,r in known.items()))
            while unresolved(w,abc,t):
                v=short(w,abc,t);y=ask(v);trace.append((v,y));w=split(w,v)[y]
            break
        w=nxt
    return action(w[0],abc,t),trace,w
def test_one(algorithm,planner,belief,memory,rule,t,ask):
    order,old=decode(memory)
    abc=perm(order,rule)
    k=sum(int(x)<<j for j,x in enumerate(old))
    path=planner.plan(abc,t,k,belief,algorithm)
    dest,trace,w=execute(path,abc,t,ask)
    if algorithm in ADAPT:belief.observe(k,w)
    return dest,trace,path
ADAPT=['full','single','online_gini','online_stop','online_voi','library']
ALGS=ADAPT+['uniform','memory','llm','simple','gini','short']
