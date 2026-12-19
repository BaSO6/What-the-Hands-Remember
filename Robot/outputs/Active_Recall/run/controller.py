"""One-shot interface. No simulator, outcome bank, raw history, change flag or question key."""
from pathlib import Path
from functools import lru_cache
from itertools import permutations
import json
import numpy as np
from seal import decode
from reader import query_role,EXT,menu,roles as encode_role,norm
from bank import scores
ROOT=Path(__file__).resolve().parents[1]
def num(x):return sum(int(b)<<j for j,b in enumerate(x))
def sides(x):return tuple((x>>j)&1 for j in range(3))
def get(p):return json.loads((ROOT/p).read_text())
def infer(command,model,logits):
    from refit import features
    class Read:
        def __getitem__(self,prompt):
            return dict(tokens=list('ABCD'),scores=list(logits(prompt)))
    params=get('extension/fitted.json')[model]['best']
    u,X=features(Read(),command)
    z=(X[:,:params['size']]if params['size']else u[:,None])@np.array(params['coef'])
    w=np.exp(z-z.max())
    return w/w.sum()
def policy(memory,task,posterior,price,ask):
    """ask(slot) -> -1 or +1. task in retry, backup, guard, pair."""
    w,old=decode(memory)
    prior=get('tables/dev_counts.json')[num([old[i]for i in w[0]])]
    probs=[];worlds=[]
    for i,n in enumerate(prior):
        if n:
            probs.append(n/sum(prior))
            worlds.append(tuple(sides(i)[w[0].index(k)]for k in range(3)))
    A=np.zeros((len(probs),6))
    assert len(posterior)==24
    for rule,pr in zip(get('tables/menu.json'),posterior):
        x,y,u,v=(w[k//3][k%3]for k in rule)
        a,b=(u,v)if x==y else(v,u);c=3-a-b
        for i,s in enumerate(worlds):
            j={'retry':a,'backup':a if s[a]else b,'guard':a if s[c]else b,'pair':c if s[a]==s[b]else a}[task]
            A[i,2*j+s[j]]+=pr
    prob=np.array(probs)
    def options(R):
        rows=(A[list(R)]*prob[list(R),None])
        v=rows.sum(0);base=int(v.argmax())
        plans=[(float(v.max()),0.,-1,())]
        # All supported subsets here have <=3 states. A first bit splits into a singleton and at most a pair.
        for j in range(3):
            groups=[tuple(i for i in R if worlds[i][j]==b)for b in (0,1)]
            if min(map(len,groups))==0:continue
            gain=sum((prob[list(g),None]*A[list(g)]).sum(0).max()for g in groups)
            p=sum(prob[i]for g in groups if len(g)>1 for i in g)
            plans.append((float(gain),float(prob[list(R)].sum()),j,groups))
            if p>0:plans.append((float(rows.max(1).sum()),float(prob[list(R)].sum()+p),j,groups))
        plans.sort(key=lambda x:(int(x[1]>prob[list(R)].sum()+1e-10),x[2]))
        return base,plans
    R=tuple(range(len(prob)));trace=[]
    while True:
        base,opts=options(R)
        best=max(opts,key=lambda x:round(x[0]-price*x[1],11))
        if best[2]<0:
            return dict(action=base,slot=base//2,step_mm=40 if base%2 else -40,reads=trace,estimated_probability=round(float(best[0]/prob[list(R)].sum()),6))
        j=best[2];value=ask(j)
        if value not in [-1,1]:raise ValueError('The local sensor must return -1 or +1.')
        trace.append(dict(slot=j,sign=value,marginal_value=round((best[0]-opts[0][0])/sum(prob[i]for i in R),6)))
        R=best[3][int(value>0)]
def run(memory,command,task,model,logits,ask):
    return policy(memory,task,infer(command,model,logits),get('extension/'+model+'/prices.json')['fit_budget'][0],ask)
def test():
    from bank import bank
    from explan import Q,ST,PR,QS
    b=(ROOT/'extension/history.bin').read_bytes()
    for m in ['gemma','qwen']:
        p=ROOT/'extension'/m;d=bank(p/'roles.jsonl')
        f=lambda text:scores(d[text])
        a=np.load(p/'decisions.npz')
        for q,t in enumerate(QS):
            probs=infer(t,m,f)
            assert np.allclose(a['fit'][q],probs)
            for j,task in enumerate(['retry','backup','guard','pair']):
                h=64+((q*37+11*j)%192)
                for i in np.flatnonzero(PR[h]):
                    rec=policy(b[2*h:2*h+2],task,probs,get('extension/'+m+'/prices.json')['fit_budget'][0],lambda k:2*sides(int(ST[h,i]))[k]-1)
                    path=sum((x['slot']+1)*4**r for r,x in enumerate(rec['reads']))
                    assert (path,rec['action'])==(a['fit_budget_p'][h,q,j,i],a['fit_budget_a'][h,q,j,i]),(m,q,j,h)
    print('Causal callback interface checked on both models, all questions and all four task types.')
if __name__=='__main__':test()
