"""No physical scores, hidden masks, gold task labels, or actual state are arguments of decide()."""
from prompt import valid,split,scorer
from environment import *
from functools import lru_cache
from math import factorial
from itertools import combinations
DEPS=[[0],[0,1],[2,0,1],[0,1,2]]
@lru_cache(None)
def weight(z):return sum(n for k,n in z)
@lru_cache(None)
def value(z,t):
    a=[0]*6
    for k,n in z:a[preferred(t,vec(k))]+=n
    return max(a)/weight(z),a.index(max(a))
@lru_cache(None)
def enough(z,t):
    return len(set(preferred(t,vec(i)) for i,n in z))==1
@lru_cache(None)
def entropy_score(z,j):
    l,r=split(z,j)
    return weight(l)*weight(r)/weight(z)**2
@lru_cache(None)
def sep(z,t,j):
    return sum(n*m for k,n in z for l,m in z if k<l and preferred(t,vec(k))!=preferred(t,vec(l)) and vec(k)[j]!=vec(l)[j])/weight(z)**2
@lru_cache(None)
def coalition(z,t,mask):
    groups={}
    for k,n in z:groups.setdefault(k&mask,[]).append((k,n))
    return sum(weight(tuple(v))*value(tuple(v),t)[0]for v in groups.values())/weight(z)
@lru_cache(None)
def phi(z,t,j):
    gains=[]
    for m in range(8):
        if (m>>j)&1:continue
        d=bin(m).count('1')
        gains.append((coalition(z,t,m|1<<j)-coalition(z,t,m))*[1/3,1/6,1/3][d])
    return sum(gains)
@lru_cache(None)
def exact(z,t):
    if enough(z,t):return 0.,-1
    def score(j):
        c=1+sum(weight(v)*exact(v,t)[0]for v in split(z,j))/weight(z)
        return round(c,12),j
    return min(map(score,valid(z)))
@lru_cache(None)
def action_deps(t,measured):
    # Plain short circuit. Returns the next direct operand needed to execute the instruction.
    a,b,c=measured
    if t==0:order=[0]
    elif t==1:order=[0]+([1]if a==0 else [])
    elif t==2:order=[2,0 if c==1 else 1]
    else:order=[0,1]+([2]if a==b else [])
    return next((j for j in order if measured[j]<0),-1)
@lru_cache(None)
def vals(z):
    return tuple(-1 if j in valid(z)else vec(z[0][0])[j]for j in range(3))
def naive(t,known,allvars=False):
    return next((i for i in (range(3)if allvars else DEPS[t])if known[i]<0),-1)
@lru_cache(None)
def decision(z,t,policy):
    if len(z)==1:return -1
    J=valid(z)
    if policy=='map':return -1
    if policy=='risk':return action_deps(t,vals(z))
    if policy=='variance':return max(J,key=lambda j:entropy_score(z,j))
    if policy=='static':return next((j for j in DEPS[t]if j in J),-1)
    if enough(z,t):return -1
    if policy=='exact':return exact(z,t)[1]
    if policy=='first':return J[0]
    if policy=='rem':return min(J,key=lambda j:sum(weight(v)for v in split(z,j)if not enough(v,t)))
    if policy=='primitive':return max(J,key=lambda j:sum(1 for a,n in z for b,m in z if a<b and preferred(t,vec(a))!=preferred(t,vec(b)) and vec(a)[j]!=vec(b)[j]))
    if policy=='fixed':return next(j for j in DEPS[t] if j in J)
    if policy=='entropy':return max(J,key=lambda j:entropy_score(z,j))
    if policy=='cut':return max(J,key=lambda j:sep(z,t,j))
    if policy=='voi':return max(J,key=lambda j:coalition(z,t,1<<j))
    if policy=='shapley':return max(J,key=lambda j:round(phi(z,t,j),12))
    if policy=='ours':
        # Separate action-conflicting pairs, preferentially inspect the feature whose
        # marginal value across all coalitions is greatest, penalize unresolved branches.
        def rank(j):
            rem=sum(weight(v)for v in split(z,j)if not enough(v,t))
            return (-rem,round(phi(z,t,j),12),round(sep(z,t,j),12),-j)
        return max(J,key=rank)
    raise KeyError(policy)
def calibrate_prompt(get,beliefs):
    # Choose threshold and presentation on the development support. Every reachable path must match full read.
    choices=[]
    for style in ['raw','table','blend']:
        margins={get(z,t,style)[1]for (z,t),n in beliefs.items()if len(z)>1}
        # Dynamic breakpoints include all hypothetical children, not true test positions.
        for z,t in list(beliefs):
            for j in valid(z):
                for v in split(z,j):
                    if len(v)>1:margins.add(get(v,t,style)[1])
        def calibrate(th):
            @lru_cache(None)
            def val(z,t):
                if len(z)==1:return 0,0
                j,x=get(z,t,style)
                if x>=th:return (0,0)if enough(z,t)else (1,0)
                r=split(z,j)
                return (max(val(u,t)[0]for u in r),1+sum(weight(u)*val(u,t)[1]for u in r)/weight(z))
            return (max(val(z,t)[0]for z,t in beliefs),sum(n*val(z,t)[1]for (z,t),n in beliefs.items())/sum(beliefs.values()))
        errors,cost,th=min((*calibrate(th),th)for th in (sorted(margins)+[100.]))
        choices.append(dict(style=style,threshold=float(th),dev_cost=cost,unsafe=errors))
    assert all(r['unsafe']==0 for r in choices)
    return choices
def execute(policy,z,t,get,cfg,ask):
    # ask is a one-cup callback. No access to the future observation or unqueried cups.
    history=[];measured=[-1]*3
    while True:
        if policy=='full':j=naive(t,measured,True)
        elif policy=='relevant':j=naive(t,measured)
        elif policy=='short':j=action_deps(t,tuple(measured))
        elif policy in ('raw','table','blend','uncal','prompt','shield'):
            if len(z)==1:j=-1
            else:
                opt=cfg[policy]if policy in cfg else cfg['prompt']
                j,x=get(z,t,opt['style'])
                if policy=='shield':
                    if enough(z,t):j=-1
                elif x>=(0 if policy=='uncal'else opt['threshold']):j=-1
        else:j=decision(z,t,policy)
        if j<0:
            if policy in ('full','short','relevant'):
                a=preferred(t,tuple(measured));assert a>=0 and measured[a//2]>=0
            else:a=value(z,t)[1]
            return a,tuple(history)
        assert measured[j]==-1
        v=ask(j);measured[j]=v;history.append(j)
        after=split(z,j)[v]
        if not after:
            # Off-support view, forget stale prior and keep only paid evidence.
            after=tuple((k,1)for k in range(8)if all(q<0 or vec(k)[i]==q for i,q in enumerate(measured)))
        z=after
