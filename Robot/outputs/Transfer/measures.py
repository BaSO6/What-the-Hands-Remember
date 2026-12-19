"""Paired physical evaluation with no model dependency."""
from pathlib import Path
import csv,sys,json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
labels=['pca1','fisher1','pca4','fisher4','mse','fisher','phys']
extra=['read','read_fisher','read_phys']
output_labels=['out_flat','out_fisher','out_phys']
def read(f):
    with f.open() as s:return list(csv.DictReader(s))
def save(f,r):
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open('w') as s:
        w=csv.DictWriter(s,fieldnames=list(r[0]),lineterminator='\n')
        w.writeheader();w.writerows(r)
def quad(v,D):return np.sqrt(max(0.,-np.einsum('i,ij,j->',v,D,v)))
def dot(a,b):return np.einsum('i,i...->...',a,b)
def observations(w,tag,T):
    f=here/'physics'/w
    ref=json.loads((f/'proof.json').read_text())
    rows=read(f/'rows.csv')
    assert ref['same_reverse'] and max(ref['worst'])<=1e-10
    assert np.array_equal(T,json.loads((here/'design'/(w+'.json')).read_text())['T'])
    assert len(rows)==len(T)*5
    origin=Rotation.from_quat(ref['initial'][3:7])
    samples=[]
    for i in range(5):
        g=rows[i::5]
        assert all(int(r['id'])==j and int(r['ms'])==50*(i+1) for j,r in enumerate(g))
        xyz=np.array([[float(r[k]) for k in ['px','py','pz']] for r in g])*1000
        rot=Rotation.from_quat([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in g])
        angle=(rot*origin.inv()).as_rotvec()*1000
        samples.append((50*(i+1),xyz,angle,np.array([float(r['hit']) for r in g])))
    return samples
def metrics(p,q,x,y,touch):
    a=p/p.sum();b=q/q.sum();v=b-a
    d=cdist(x,x)
    loc=np.linalg.norm(dot(v,x-x[0]))
    pos=quad(v,d)
    rot=quad(v,cdist(y,y)) if y is not None else np.nan
    angle=np.linalg.norm(dot(v,y)) if y is not None else np.nan
    contact=abs(dot(v,touch-touch[0]))
    raw=dot(q-p,touch)
    # d' = 1-exp(-||x-y||/mm), diameter sqrt(2) in energy distance.
    # Triangle inequality |D(full,full)-D(conditional,conditional)| <= sqrt(2)*(tail_p+tail_q).
    bounded=quad(v,-np.expm1(-d))
    uncertainty=np.sqrt(2)*max(2.-p.sum()-q.sum(),0.)
    known=np.sqrt(max(0.,np.einsum('i,ij,j->',q-p,np.exp(-d),q-p)))
    tail=np.hypot(1.-p.sum(),1.-q.sum())
    return dict(position=pos,rotation=rot,mean_mm=loc,mean_mrad=angle,contact=contact,nonconstant=int(np.ptp(touch)>0),
                contribution=abs(raw),hit_lo=raw-(1.-p.sum()),hit_hi=raw+1.-q.sum(),bounded=bounded,
                lower=max(0.,bounded-uncertainty,known-tail),upper=min(np.sqrt(2.),bounded+uncertainty,known+tail))
def evalone(f,tag,kinds):
    w=f.stem;a=np.load(f);p=a['raw'];t=a['T']
    obs=observations(w,tag,t)
    def greedy_index(key):
        u=a[key+'_greedy']
        if len(u)!=7:return None
        i=np.flatnonzero((t[:,:6]==u[:6]).all(1)&((t[:,6]>=31809)==(u[6]>=31809)))
        return int(i[0]) if len(i) else None
    ig=greedy_index('raw')
    times=[];cases=[]
    for m in kinds:
        q=a[m]
        assert np.isfinite(q).all() and min(q)>=0 and 0<q.sum()<=1+1e-12
        np.testing.assert_allclose(a[m+'_cond'].prod(1),q,rtol=2e-12,atol=0)
        jg=greedy_index(m)
        head=dict(world=w,task=int(w[-2:]),method=m,p=p.sum(),q=q.sum(),tv=(abs(q-p).sum()+abs(q.sum()-p.sum()))/2,
            greedy=int(np.array_equal(a['raw_greedy'],a[m+'_greedy'])) if len(a['raw_greedy'])==7 else np.nan,in_tree=int(len(a[m+'_greedy'])==7))
        sub=[]
        for ms,x,y,c in obs:
            r=metrics(p,q,x,y,c)
            if ig is not None and jg is not None:
                r.update(greedy_mm=np.linalg.norm(x[ig]-x[jg]),greedy_contact=abs(float(c[ig])-float(c[jg])))
            else:r.update(greedy_mm=np.nan,greedy_contact=np.nan)
            times.append(dict(**head,ms=ms,**r));sub.append(r)
        cases.append(dict(**head,**{k:np.mean([r[k] for r in sub]) for k in sub[0]}))
    return times,cases
