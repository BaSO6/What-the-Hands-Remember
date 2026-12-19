from decimal import Decimal as D, getcontext
from pathlib import Path
import json,numpy as np,csv,hashlib
getcontext().prec=72
name='g10_08_06';P=['raw','fisher','equal','transfer']
z=np.load('../G10_Final/new/by_state/'+name+'/probabilities.npz')
T=z['T'];g=z['raw_N_greedy'];mats=[z[k+'_N_cond'] for k in P];kl=[D(0)]*3
for j in range(1,7):
 m=(T[:,:j]==g[:j]).all(1)
 ix=np.flatnonzero(m)[np.unique(T[m,j],return_index=True)[1]]
 reach=np.prod(list(map(D,mats[0][ix[0],:j])))
 def law(a):
    p=list(map(D,a[ix,j]));p.append(max(D('1e-15'),D(1)-sum(p)))
    return [x/sum(p) for x in p]
 p=law(mats[0])
 for n,a in enumerate(mats[1:]):
    q=law(a);kl[n]+=reach*sum(x*(x/y).ln() for x,y in zip(p,q))
row=next(t for t in csv.DictReader(open('results/exit.csv')) if t['name']==name)
np.testing.assert_allclose([float(x) for x in kl],[float(row['on_'+k]) for k in ['Fisher','equal','transfer']],rtol=.0001)
f=Path('../ACL_KV_20261215/next_results/third_metrics.csv')
z={(r['uid'],r['method']):r for r in csv.DictReader(f.open())}
ids=sorted(k for (k,s) in z if s=='WF3')
assert len(ids)==160 and len(set(z[k,'WF3']['seed'] for k in ids))==160
for k in ids:
 a,b=[z[k,s] for s in ('WF3','WT3')]
 assert a['seed']==b['seed'] and a['bytes']==b['bytes'] and a['bits']==b['bits']=='3'
tasks=sorted(set(k.rsplit('_',1)[0] for k in ids));assert len(tasks)==40
assert all(len([v for v in ids if v.startswith(k+'_')])==4 for k in tasks)
out=dict(decimal_KL={k:str(v) for k,v in zip(P[1:],kl)},third_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
for key in ['kl','error']:
 a,b=np.array([[float(z[k,s][key]) for k in ids] for s in ('WF3','WT3')])
 out[key]=dict(n=len(ids),win=int((a<b).sum()),baseline=b.mean(),candidate=a.mean(),gain=1-a.sum()/b.sum())
print(out);Path('results/verify_old.json').write_text(json.dumps(out,indent=2))
