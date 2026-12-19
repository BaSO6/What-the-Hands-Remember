from memory import *
import math, csv
from functools import lru_cache
from itertools import combinations,product
ROOT=R
models=['gemma','qwen']
G=np.array(read(R/'groups.json')['groups']);N=len(G)
GT=np.tile(np.repeat(np.arange(4),2),(N,1))
TID=G[np.arange(N)[:,None],GT]
E=np.load(R/'phys/endpoint.npy').astype(bool)
original=np.load(R/'phys/tail.npz')['target_q']
assert E.shape==(100,100)
def check_actions():
    for g,ix in enumerate(G):
        for method in ['rich','tail','U','L','W']:
            _,q,_=load(g,method)
            assert np.array_equal(q,original[ix])
def file(m,phase):return R/'logits'/f'{phase}_{m}.jsonl'
@lru_cache(None)
def bank(m,p):
    js=rows(file(m,p))
    a={tuple(v['id']):v for v in js}
    assert len(a)==len(js)==N*4*(4*8 if p=='p0'else 3*(8*3+2))
    assert all(np.isfinite(v['scores']).all() for v in js)
    return a
def read_scores(m,p,typ,n='D',null=False):
    a=bank(m,p)
    ss=[];tok=0;valid=0
    for g in range(N):
        matrix=[]
        for h in ([8]if null else range(8)):
            l=[]
            for j in range(4):
                v=a[typ,n,g,h,j];s=np.array(v['scores'])
                tok+=v['tokens']
                valid+=v['top'].strip() in (('Yes','No')if n=='I'else ('A','B','C','D'))
                l.append(float(s[0]-s[1]) if n=='I'else np.roll(s,j))
            matrix.append(np.array(l)if n=='I'else np.mean(l,axis=0))
        ss.append(matrix)
    return np.stack(ss),dict(tokens=tok,legal=int(valid),calls=4*N*(1 if null else 8))
def eval_choice(z,shift=0):
    k=z.argmax(-1)
    slot=(k+shift)%4
    did=G[np.arange(N)[:,None],slot]
    return E[did,TID]*1.,slot,((z==z.max(-1,keepdims=True)).sum(-1)>1)
def metric(z,shift=0):
    y,s,t=eval_choice(z,shift)
    return dict(success_count=int(y.sum()),n=int(y.size),success=float(y.mean()),retrieval=float(np.mean(s==GT)),tied=int(t.sum()))
def wgen(n):
    return np.random.default_rng(2026121912).multinomial(n,np.ones(n)/n,10000)/n
B=wgen(N)
def stat(x,mask=None,num=1):
    x=np.array(x,float)
    if mask is None:mask=np.ones(x.shape,bool)
    sx=np.where(mask,x,0).reshape(len(x),-1).sum(1)
    den=mask.reshape(len(x),-1).sum(1)
    take=den>0;n=int(take.sum())
    if not n:return dict(n=0,groups=0)
    w=B if n==N else wgen(n)
    yt=(w@sx[take])/(w@den[take])
    return dict(n=int(den.sum()),groups=n,avg=float(sx.sum()/den.sum()),ci=np.quantile(yt,[.025,.975]).tolist(),lower=float(np.quantile(yt,.025/num)))
def save(name,obj,files):
    p=R/f'{name}.json'
    if p.exists():
        def cmp(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:cmp(x[k],y[k])
            elif isinstance(x,(float,list)):assert np.allclose(x,y,rtol=0,atol=1e-10)
            else:assert x==y,(x,y)
        cmp(obj,read(p))
    else:
        with p.open('x')as h:json.dump(obj,h,indent=1,ensure_ascii=False)
    seal([p,*files],R/f'{name}.lock')
def p0():
    check(R/'inference.lock');check(R/'release.lock');check(R/'payload.lock');check_actions()
    o={}
    for m in models:
        d=o[m]={};s={}
        for typ in ['rich','last','tail','null']:
            z,b=read_scores(m,'p0',typ)
            s[typ]=eval_choice(z)[0]
            d[typ]=dict(**metric(z),**b)
            if typ=='rich':
                d['shift']=metric(z,1)
                d['exact_uniform']=float(np.mean(E[G[:,:,None],G[:,None,:]]))
        for name in ['last','tail','null']:
            d['vs_'+name]=stat(s['rich']-s[name])
        d['passed']=bool(N>=8 and d['vs_last']['ci'][0]>0)
        print(m,{k:v['success_count'] for k,v in d.items()if type(v)==dict and 'success_count'in v},d['vs_last'],d['vs_tail'],d['passed'])
    save('p0',o,[R/'score.py',R/'inference.lock',R/'phys/endpoint.npy',R/'phys/tail.npz']+[file(m,'p0')for m in models])
def p1():
    check(R/'p0.lock');check(R/'semantic.lock')
    a,b=[np.array(read(R/f'review{i}.json'),bool) for i in (1,2)]
    mask=a&b
    o=dict(inclusion=[int(a.sum()),int(b.sum()),int(mask.sum())])
    for m in models:
        d=o[m]={}
        z,_=read_scores(m,'p0','rich')
        y,s,t=eval_choice(z)
        y=y.reshape(N,4,2).astype(bool);s=s.reshape(N,4,2)
        for label,F in [('all',np.ones_like(mask)),('strict',mask)]:
            r=d[label]={'flips':stat(y[:,:,0]!=y[:,:,1],F),'switch':stat(s[:,:,0]!=s[:,:,1],F),'both':stat(y.all(-1),F),
                'fail_to_pass':int((F&~y[:,:,0]&y[:,:,1]).sum()),'pass_to_fail':int((F&y[:,:,0]&~y[:,:,1]).sum())}
            r['passed']=bool(r['flips']['groups']>=8 and r['flips']['ci'][0]>0)
        pairs=np.array(list(combinations(range(4),2)))
        conflict=np.array([[not (E[ix,ix[i]]&E[ix,ix[j]]).any()for i,j in pairs]for ix in G])
        d['different']=stat(y[:,pairs].all(2),np.broadcast_to(conflict[:,:,None],(N,len(pairs),2)))
        d['both_regimes_pass']=d['all']['passed']and d['strict']['passed']
        print(m,d['all']['flips'],d['strict']['flips'],d['different'],d['both_regimes_pass'])
    save('p1',o,[R/'p0.lock',R/'semantic.lock'])
if __name__=='__main__':
    {'p0':p0,'p1':p1}[sys.argv[1]]()
