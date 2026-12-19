"""Witness stopping conditioned on a single decoded task, without reading environment labels."""
import numpy as np
from controller import get,decode,num,sides,infer
from functools import lru_cache
@lru_cache(None)
def static():
    return get('tables/menu.json'),get('tables/dev_counts.json')
@lru_cache(None)
def plan(z,task):
    # Role order, action bit and candidate worlds, with integer weights.
    def act(s):
        i={'retry':0,'backup':0 if s[0]else 1,'guard':0 if s[2]else 1,'pair':2 if s[0]==s[1]else 0}[task]
        return 2*i+s[i]
    possible=sorted({act(s)for s,n in z})
    if len(possible)==1:return possible[0],None,[]
    def val(mask):
        groups={}
        for s,n in z:
            key=num(s)&mask
            groups.setdefault(key,[0]*6)[act(s)]+=n
        return sum(max(a) for a in groups.values())
    choices=[]
    for j in range(3):
        children=[tuple((s,n)for s,n in z if s[j]==v)for v in (0,1)]
        if not all(children):continue
        unresolved=sum(sum(n for _,n in child)for child in children if len({act(s)for s,_ in child})>1)
        # Six times the unnormalised Shapley value keeps tie-breaking exact.
        shap=sum((2,1,2)[bin(m).count("1")]*(val(m|1<<j)-val(m)) for m in range(8)if not m&(1<<j))
        cut=sum(n*v for s,n in children[0]for r,v in children[1]if act(s)!=act(r))
        choices.append(((-unresolved,shap,cut,-j),j))
    return None,max(choices)[1],possible
def decide(memory,task,rule,ask):
    w,old=decode(memory);menu,counts=static()
    x,y,u,v=(w[k//3][k%3]for k in menu[rule])
    a,b=(u,v)if x==y else (v,u)
    if a==b: b=next(i for i in w[0] if i!=a)
    roles=(a,b,3-a-b)
    p=counts[num(old[i]for i in w[0])]
    z=tuple((tuple(sides(k)[w[0].index(i)]for i in roles),n)for k,n in enumerate(p)if n)
    trace=[]
    while z:
        act,j,conflict=plan(z,task)
        if j is None:
            slot=roles[act//2]
            return dict(action=2*slot+act%2,slot=slot,step_mm=40 if act%2 else -40,reads=trace,
                        remaining_states=len(z),rule=int(rule))
        k=roles[j];val=ask(k)
        if val not in (-1,1):raise ValueError('Expected a local reading of -1 or +1')
        trace.append(dict(slot=k,sign=val,actions_before=sorted(2*roles[a//2]+a%2 for a in conflict)))
        z=tuple((s,n)for s,n in z if s[j]==(val>0))
    raise ValueError('Unsupported history or observation. Obtain a new observation before acting.')
def run(memory,command,task,model,logits,ask):
    return decide(memory,task,int(np.argmax(infer(command,model,logits))),ask)
