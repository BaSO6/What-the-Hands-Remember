"""Run alongside raw_vectors.npz or in the package. Only requires Python + NumPy."""
import numpy as np
from pathlib import Path
import csv
work=Path(__file__).resolve().parent
directory=work if (work/'raw_vectors.npz').exists() else work/'results'
data=np.load(directory/'raw_vectors.npz')
weights=np.array([.5,.125,.125,.125,.125])
def rank(v):
    # Average rank for exact ties, offset does not affect correlation
    return (v[None,:]<v[:,None]).sum(1)+.5*(v[None,:]==v[:,None]).sum(1)
rows=[];out=[]
for tag in 'ABC':
    get=lambda k:data[tag+'_'+k].astype(float)
    x=get('source').mean(1)-np.repeat(get('anchor').mean(1),4,axis=0)
    q=get('target').mean(1)-get('control').mean((0,1))
    dot=np.einsum('icd,jcd->ijc',x,q)
    norm=np.linalg.norm(x,axis=2)[:,None,:]*np.linalg.norm(q,axis=2)[None,:,:]
    strength=abs(get('true')).mean((0,3))
    predictors={'abs_dot':abs(dot)@weights,'abs_cos':abs(dot/norm)@weights,'norm_product':norm@weights,
        'target_norm':np.broadcast_to(np.linalg.norm(q,axis=2)@weights,(32,32)),'semantic':np.einsum('id,jd->ij',get('semantic'),get('semantic'))}
    for i in range(32):
        for j in range(32):
            if i==j:continue
            rows.append(dict(panel=tag,k=i,j=j,strength=strength[i,j],**{k:v[i,j] for k,v in predictors.items()}))
    for name,v in predictors.items():
        rho=[]
        for k in range(32):
            others=np.arange(32)!=k
            rho.append(np.corrcoef(rank(v[k,others]),rank(strength[k,others]))[0,1])
        lo,hi=np.quantile(np.array(rho)[np.random.default_rng(991).integers(0,32,(5000,32))].mean(1),[.025,.975])
        out.append(dict(panel=tag,predictor=name,rho=np.mean(rho),lo=lo,hi=hi))
        print(tag,name,round(np.mean(rho),6))
for name,rr in [('geometry',rows),('ranks',out)]:
    with (directory/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
