from styles import *
from bank import *
import numpy as np
def norm(x):
    x=np.array(x,float)
    return (x-x.mean(axis=-1,keepdims=True))/np.maximum(x.std(axis=-1,keepdims=True),.25)
def field_score(ps,text,i):
    a=[]
    for j in (0,1):
        prompt,perm=parse(text,j,i)
        z=norm(scores(ps[j][prompt]))[np.argsort(perm)]
        a.append(z[[fields(r)[j]for r in R]])
    return a
def calibrate(m):
    root=Path('results')/m
    b=bank(root/'dev_direct.jsonl');ps=[bank(root/f'dev_p{i}.jsonl')for i in(0,1)]
    tst=np.array(A)[:,D['probe_ids']]
    acc=[]
    for s in range(3):
        x=norm([[scores(b[direct(w,d['text'],s)])for w in D['probes']]for d in dev()])
        correct=tst==x.argmax(-1)
        sim=x[:,np.arange(8),tst].mean(-1)
        print(m,s,correct.mean(),correct[:9].mean(),correct[9:].mean(),(sim.argmax(-1)==np.arange(33)).sum())
        acc.append(int(correct.sum()))
    u=np.array([[field_score(ps,r['text'],i)for r in dev()]for i in range(2)])
    for y in [u[0],u[1],u.mean(0)]:
        pred=y.sum(1).argmax(-1)
        print('parse',(pred==np.arange(33)).sum(),(tst[pred]==tst).mean())
    return dict(correct=acc,order=sorted(range(3),key=lambda i:-acc[i]))
if __name__=='__main__':
    out={m:calibrate(m)for m in ['gemma','qwen']}
    Path('tables/selection.json').write_text(json.dumps(out,indent=2))
