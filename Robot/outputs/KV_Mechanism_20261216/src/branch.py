"""Independent G10 branch decomposition. Run at KV_Mechanism folder."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.special import rel_entr
def stable(p,q):
    # Sum generalized KL across categories. Cancels the linear terms analytically.
    z=(p-q)/q;small=np.abs(z)<1.e-3
    u=z[small]
    y=rel_entr(p,q)-p+q
    y[small]=q[small]*u**2*(1/2+u*(-1/6+u*(1/12+u*(-1/20+u*(1/30-u/42)))))
    assert np.all(y>=0)
    return y.sum(0)

root=Path('../G10_Final/new')
pol=['raw','fisher','equal','transfer']
data=[]
def each(fp):
 name=fp.parent.name
 with np.load(fp) as a:
    T=a['T'].copy();T[:,6]=T[:,6]>=31809
    G=np.stack([a[k+'_N_greedy'] for k in pol])
    G[:,6]=G[:,6]>=31809
    agree=bool((G==G[0]).all())
    P=np.stack([a[k+'_N_q'] for k in pol],axis=1)
    cond=np.stack([a[k+'_N_cond'] for k in pol],axis=2);mass=np.stack([a[k+'_N_mass'] for k in pol],axis=1)
    for i,k in enumerate(pol):np.testing.assert_allclose(mass[:,i],a[k+'_N_cond'].prod(1),atol=1e-50)
 assert P.shape==(96,4) and (P>0).all()
 np.testing.assert_allclose(P,mass/mass.sum(0))
 phy=root/'physics'/name/'rows.csv'
 X=list(csv.DictReader(open(phy)))
 assert all(int(r['id'])==i//5 and int(r['ms'])==50*(i%5+1) for i,r in enumerate(X))
 xyz=np.array([[float(r[k])*1000 for k in ['px','py','pz']] for r in X]).reshape(96,5,3)
 D=np.linalg.norm(xyz[None]-xyz[:,None],axis=-1)
 v=P[:,1:]-P[:,:1]
 phys=np.sqrt((-np.einsum('im,ijt,jm->mt',v,D,v)).clip(min=0)).mean(1)
 g=(T==G[0]).all(1);assert g.sum()==1
 # Array of on and off totals. Sum between-child variance, entropy and KL over all prefixes.
 A=np.zeros((2,6));path=np.zeros(3);naive=np.zeros(3)
 for j in range(1,7):
    for h in set(map(tuple,T[:,:j])):
        sel=(T[:,:j]==h).all(1)
        k=int(tuple(G[0,:j])!=h)
        x=np.average(xyz[sel],0,weights=P[sel,0])
        
        ix=np.unique(T[sel,j],return_index=True)[1]
        branch=cond[sel,j,:][ix]
        reach=cond[sel,:j,0][0].prod()
        A[k,0]+=reach
        other=1-branch.sum(0)
        assert min(other)>-1e-12
        prob=np.vstack([branch,other.clip(1e-15)])
        prob/=prob.sum(0)
        A[k,1]-=reach*(prob[:,0]*np.log(prob[:,0])).sum()
        div=stable(prob[:,:1],prob[:,1:])
        A[k,3:]+=reach*div
        if not k:
            path+=div
            naive+=reach*rel_entr(prob[:,:1],prob[:,1:]).sum(0)
        for c in np.unique(T[sel,j]):
            node=sel&(T[:,j]==c); n=P[node].sum(0)
            y=np.average(xyz[node],0,weights=P[node,0])
            A[k,2]+=n[0]*np.sum((y-x)**2)/5
            
 # Check conditional variance directly from the 96 leaves.
 check=0.
 for first in np.unique(T[:,0]):
    m=T[:,0]==first
    center=np.average(xyz[m],axis=0,weights=P[m,0])
    check+=np.sum(P[m,0,None,None]*(xyz[m]-center)**2)/5
 np.testing.assert_allclose(A[:,2].sum(),check,atol=1e-12)
 data.append(A.copy());KL=A.sum(0)[3:]
 r=A[1]/A.sum(0)
 i,j=A[0,3:].argmin(),KL.argmin()
 return dict(name=name,task=int(name.split('_')[1]),coverage=mass[:,0].sum(),greedy_q=P[g,0].item(),greedy_mass=mass[g,0].item(),exposure=r[0],entropy=r[1],variance=r[2],share_mean=r[3:].mean(),share_pool=A[1,3:].sum()/KL.sum(),abs_off=A[1,3:].mean(),abs_on=A[0,3:].mean(),agree=int(agree),single=pol[i+1],joint=pol[j+1],switch=int(i!=j),better=int(phys[j]<phys[i]),before=phys[i],after=phys[j],on_Fisher=A[0,3],on_equal=A[0,4],on_transfer=A[0,5],total_Fisher=KL[0],total_equal=KL[1],total_transfer=KL[2],unweighted=pol[1+path.argmin()],naive=pol[1+naive.argmin()],before_path=phys[path.argmin()],before_naive=phys[naive.argmin()],p_sha=hashlib.sha256(fp.read_bytes()).hexdigest(),x_sha=hashlib.sha256(phy.read_bytes()).hexdigest())
rows=[each(fp) for fp in sorted((root/'by_state').glob('*/probabilities.npz'))]
assert len(rows)==72
with open('results/exit.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
d={k:np.array([r[k] for r in rows]) for k in rows[0]}
task=d['task'];u=np.unique(task);assert len(u)==9 and (task.reshape(-1,8)==u[:,None]).all()
boot=(np.random.default_rng(20261216).integers(9,size=(10000,9,1))*8+np.arange(8)).reshape(-1,72)
def rho(x,y):
 a,b=[rankdata(t,axis=-1) for t in (x,y)]
 a-=a.mean(-1,keepdims=True);b-=b.mean(-1,keepdims=True)
 return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def stats(x,y):
 a,b=d[x],d[y]
 Z=np.column_stack([task[:,None]==u,rankdata(d['exposure'])])
 def res(t,z=Z):
    r=rankdata(t);return r-z@np.linalg.lstsq(z,r,rcond=None)[0]
 return dict(r=float(rho(a,b)),ci=np.percentile(rho(a[boot],b[boot]),[2.5,97.5]).tolist(),within_ranks=float(np.corrcoef(res(a,Z[:,:-1]),res(b,Z[:,:-1]))[0,1]),partial_exposure_task=float(np.corrcoef(res(a),res(b))[0,1]),leave_one={str(k):float(rho(a[task!=k],b[task!=k])) for k in u})
def choice(idx):
 a,b=[d[k][idx] for k in ('before','after')]
 return dict(n=len(a),agree=int(d['agree'][idx].sum()),switch=int((a!=b).sum()),same_switch=int(((a!=b)&(d['agree'][idx]==1)).sum()),better=int((b<a).sum()),worse=int((a<b).sum()),before=a.mean(),after=b.mean(),gain=1-b.sum()/a.sum())
out=dict(means={k:d[k].mean() for k in list(d)[2:11]},assoc={x+'_'+y:stats(x,y) for x in ('entropy','variance') for y in ('share_mean','share_pool','abs_off','abs_on')},choice=choice(task>=0),leave_one={str(k):choice(task!=k) for k in u},gain_ci=np.percentile(1-d['after'][boot].sum(1)/d['before'][boot].sum(1),[2.5,97.5]).tolist())
S=np.array(data).sum(0)
out['pooled']={label:frac for label,frac in zip(['exposure','entropy','variance','fisher','equal','transfer'],S[1]/S.sum(0))}
for key in ['path','naive']:
    x,y=d['before_'+key],d['after']
    out[key]=dict(switch=int((x!=y).sum()),gain=1-y.sum()/x.sum(),better=int((y<x).sum()),worse=int((y>x).sum()))
out['differences']=[s for s,a,b in zip(d['name'],d['single'],d['naive']) if a!=b]
Path('results/exit.json').write_text(json.dumps(out,indent=2))
print(out["pooled"],out["differences"]);print(out['means'],out['choice'],out['gain_ci'],out['leave_one']['7'])
for k,v in out['assoc'].items():print(k,*list(v.values())[:4])
