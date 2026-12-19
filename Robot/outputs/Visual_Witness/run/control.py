"""Policy constructed without any current pose, image, or image filename."""
from design import *
from prompts import predict
from functools import lru_cache
from fractions import Fraction
@lru_cache(None)
def impurity(w,abc,t,v):
    return sum(Fraction(sum(n*n for n in outcomes(g,abc,t).values()),len(g)) for g in split(w,v).values())
@lru_cache(None)
def tree(w,abc,t,wide):
    if not unresolved(w,abc,t):return 0,-1
    def cost(v):
        future=sum(tree(g,abc,t,wide)[0] for g in split(w,v).values())
        return len(w)+future,-impurity(w,abc,t,v),v
    c,_,v=min(map(cost,options(w,wide)))
    return c,v
def short(w,abc,t):
    a,b,c=abc
    x,y,z=s(w[0])
    cond={0:[a],1:[a,b]if not s(w[0])[a]else [a],2:[c,a if s(w[0])[c]else b],3:[a,b,c]if s(w[0])[a]==s(w[0])[b]else[a,b]}[t]
    return next(v for v in cond if len(split(w,v))>1)
def select(w,abc,t,pol,prompt,wide):
    if not unresolved(w,abc,t):return -1
    allow=options(w,wide)
    if pol.startswith('llm'):return prompt(w,abc,t,int(pol[-1]))
    if pol=='short':return short(w,abc,t)
    if pol=='anchor':
        k=short(w,abc,t)
        if w==ROOT and t!=0:
            if wide:return 5
            if k!=1:return 3 if k==0 else 4
            other=abc[0]if t==2 else abc[1]
            return 3 if other==0 else 4
        return k
    if pol=='ours':return tree(w,abc,t,wide)[1]
    def rank(v):
        left,correct,waste,conflict=step(w,abc,t,v)
        return dict(stop=-left,voi=correct,entropy=-waste,cut=-conflict,gini=impurity(w,abc,t,v),stopvoi=(-left,correct))[pol]
    return max(allow,key=rank)
SIMPLE=['short','anchor','stop','voi','stopvoi','entropy','cut','gini']
def build(m):
    prompt=predict(m)
    table={};means={}
    for wide in (False,True):
        for j,abc in enumerate(PERMS):
            for t in range(4):
                data={}
                for pol in SIMPLE+['ours']+([]if wide else ['llm0','llm1','llm2']):
                    block={w:select(w,abc,t,pol,prompt,wide) for w in nodes(abc,t,wide)}
                    a=0
                    for z in ROOT:
                        w=ROOT
                        while w in block:
                            v=block[w]
                            assert v in options(w,wide)
                            w=split(w,v)[obs(z,v)];a+=1
                        assert not unresolved(w,abc,t)
                    means[(wide,j,t,pol)]=a/16
                    data[pol]={str(sum(1<<x for x in w)):v for w,v in block.items()}
                table[f'{int(wide)}-{j}-{t}']=data
    return table,means
def read_policy(abc,t,method,table,ask,wide=False,old=None):
    '''Only ask(view_id) returns evidence. The local fallback reuses paid views.'''
    model=table[f'{int(wide)}-{PERMS.index(abc)}-{t}']
    rule='ours' if method in ['independent','center','opposed']else method
    w=ROOT; seen={};inconsistent=False
    while unresolved(w,abc,t):
        key=str(sum(1<<i for i in w))
        if inconsistent or method=='independent':
            # A deliberately weaker inversion: do not carry over rail estimates.
            # Ask a new local whenever policy would depend on the forgotten rail bit.
            if method=='independent' and not seen:v=model[rule][key]
            else:v=short(w,abc,t)
        elif method=='memory':
            from myopic import choose
            v=choose(abc,t,old,w,wide)
        else:v=model[rule][key]
        assert v not in seen
        y=tuple(ask(v));seen[v]=y
        if method=='independent' and v>=3:
            # Retain only the individually identified, non-central offsets.
            g=tuple(i for i in w if all(not a or int(a>0)==s(i)[v-3+k]for k,a in enumerate(y)))
        elif method=='center' and v>=3:
            g=tuple(i for i in w if all(int(a>0)==s(i)[v-3+k]for k,a in enumerate(y)))
            inconsistent=True
        else:g=split(w,v).get(y,())
        if not g:
            inconsistent=True
            g=tuple(i for i in ROOT if all(s(i)[u]==r[0] for u,r in seen.items() if u<3))
        w=g
    return action(w[0],abc,t),tuple(seen)
