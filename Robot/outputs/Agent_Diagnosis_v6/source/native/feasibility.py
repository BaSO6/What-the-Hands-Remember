"""A primal and dual check of the local frontier on the archived cup grid."""
from pathlib import Path
import numpy as np
from stats import store
root=Path(__file__).resolve().parent
z=dict(np.load(root/'operators.npz'))
s=dict(np.load(root.parent/'exchange/data/contact.npz'))
assert np.array_equal(z['T'],s['grid']) and np.array_equal(z['H'],s['cup'])
np.testing.assert_allclose(z['p'],s['prob'],rtol=1e-12,atol=1e-30)
p=z['p']; H=z['H']; J=z['J']
G=np.column_stack([a[:,None]==np.unique(a) for a in z['T'].T]).astype(float)
assert np.allclose(np.sort(G.T@J,axis=0),np.sort(z['CJ'],axis=0))
# Require the observed grid mass to stay fixed even in relaxed comparisons.
v=J.sum(axis=0)
_,_,vt=np.linalg.svd(v[None],full_matrices=True)
Z=vt[1:].T
B=G.T@J@Z
_,vals,Vt=np.linalg.svd(B,full_matrices=True)
r=int(sum(vals>1e-12*vals[0]))
assert r==18 and (vals[r-1]/vals[0])>1e-8
s2=np.zeros(Z.shape[1]);s2[:r]=vals[:r]**2
def solve(h,eta):
    g=Z.T@J.T@h
    c=Vt@g
    if eta==0:
        w=c.copy();w[:r]=0
        upper=np.linalg.norm(w)
    else:
        def at(lam):
            w=c/(1+lam*s2)
            return w/np.linalg.norm(w)
        def gap(lam):return np.linalg.norm(np.sqrt(s2)*at(lam))-eta
        lam=0.
        if gap(0)>0:
            hi=1.
            while gap(hi)>0:hi*=2
            lo=0.
            for _ in range(100):
                mid=(hi+lo)/2
                if gap(mid)>0:lo=mid
                else:hi=mid
            lam=hi
        w=at(lam)
        upper=np.sqrt((1+lam*eta**2)*(c**2/(1+lam*s2)).sum())
    x=Z@(Vt.T@(w/np.linalg.norm(w)))
    d=J@x
    leak=np.linalg.norm(G.T@d)
    assert abs(d.sum())<1e-12 and leak<=eta+1e-12 and abs(np.linalg.norm(x)-1)<1e-12
    assert abs(upper-d@h)<1e-12
    return d@h,upper,leak,x
rows=[]
directions=[]
for i,h in enumerate(H):
    for eta in [0,1.e-5,1.e-4,.001,.01,.1,1.,10.]:
        gain,upper,leak,x=solve(h,eta)
        rows.append(dict(ms=(i+1)*50,tolerance=eta,achieved=gain,upper=upper,leak=leak,free=np.linalg.norm(J.T@h),
                         fixed_mass=np.linalg.norm(Z.T@J.T@h)))
        directions.append(x)
        if i==4:print('%g %0.10f %.10f %.3g'%(eta,gain,leak,upper-gain))
store(root/'feasibility.csv',rows)
print('All 40 local optimization problems checked, max primal-dual gap',max(abs(row['achieved']-row['upper']) for row in rows))
