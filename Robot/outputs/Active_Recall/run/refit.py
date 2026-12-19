"""A low-dimensional, attribute-tied contrast decoder. All language fitting uses earlier questions."""
from reader import *
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from itertools import permutations
XDIR=Path('extension')
M=menu();G=np.array([roles(r)for r in M]);D=np.arange(6)
def features(d,t):
    logits=[]
    for c in EXT:
        z=[]
        for k in range(4):
            q,p=query_role(t,c,k)
            z.append(np.array(scores(d[q]))[np.argsort(p)])
        logits.append(z)
    raw=np.stack(logits)
    x=norm(raw).mean(1)
    soft=softmax(raw,axis=2).mean(1)
    centered=raw-raw.mean(-1,keepdims=True)
    gaps=centered.mean(1)/4
    # Project out global preference across descriptions, then separate
    # condition membership, branch polarity, and response to label substitutions.
    original=x[D,G].sum(1)
    blocks=[]
    for z in [x,gaps,soft,norm(gaps),norm(raw).std(1)]:
        z=z-z.mean(0,keepdims=True)
        # Candidate rule-dependent 6*4 evidence summarized with 4x4 role calibration.
        matched=np.einsum('rik,ij->rkj',np.eye(4)[G],z)
        blocks.append(matched.reshape(24,-1))
    return original,np.column_stack(blocks)
def fit_model(m):
    def data(d,rr):
        rows=json.loads(Path(rr).read_text())
        b=bank(d)
        v=[features(b,r['text'])for r in rows]
        y=[next(i for i,u in enumerate(G)if tuple(u)==roles(r['rule']))for r in rows]
        return np.array([x[0]for x in v]),np.array([x[1]for x in v]),np.array(y)
    v=[data(XDIR/'training'/f'{m}.jsonl',XDIR/'training'/'old.json'),data(Path('results')/m/'roles.jsonl','tables/key.json')]
    def coef(X,y,c):
        def obj(b):
            u=X@b;z=softmax(u,axis=1)
            loss=np.sum(logsumexp(u,axis=1)-u[np.arange(len(y)),y])
            z[np.arange(len(y)),y]-=1
            return loss+.5*c*b@b,np.einsum('ij,ijk->k',z,X)+c*b
        return minimize(obj,np.zeros(X.shape[2]),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-12)).x
    tests=[]
    for size in (0,16,32,48,64,80):
        for c in ((.1,)if size==0 else (1.,10.,50.)):
            def f(u):return u[1][:,:,:size]if size else u[0][:,:,None]
            preds=np.concatenate([f(v[i])@coef(f(v[1-i]),v[1-i][2],c)for i in [0,1]])
            y=np.concatenate([e[2]for e in v])
            score=np.mean(logsumexp(preds,axis=1)-preds[np.arange(len(y)),y])
            tests.append(dict(size=size,c=c,nll=float(score),accuracy=float(np.mean(preds.argmax(1)==y)),coef=coef(np.concatenate([f(u)for u in v]),y,c).tolist()))
    best=min(tests,key=lambda x:x['nll'])
    print(m,[(u['size'],u['c'],round(u['nll'],3),round(u['accuracy'],3))for u in tests])
    return dict(best=best,simple=tests[0],cv=tests)
if __name__=='__main__':
    models={m:fit_model(m)for m in ['gemma','qwen']}
    (XDIR/'fitted.json').write_text(json.dumps(models,indent=1))
