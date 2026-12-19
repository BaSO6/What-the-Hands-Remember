"""Independent computation of all selected primary risks and probe-masking checks."""
from pathlib import Path
import csv
import numpy as np
from menu import generate,cost
from menu_score import predict,geometry
root=Path(__file__).resolve().parent
def load(file):
    return dict(np.load(root/file))
z=load('census.npz')
x=load('../exchange/data/evidence.npz')
s=load('../exchange/data/swaps.npz')
w=load('selected.npz')
meas=list(csv.DictReader((root/'census.csv').open()))
assert len(meas)==1152 and w['ids'].shape==(72,4,5)
error=[];hashes=set();gap=[];valid=0
for i,name in enumerate(x['name']):
    size=x['n'][i]*64
    a=generate(x['policies'][i,3,:size],s['maps'][i,0,:size],i)
    assert np.all(abs(a.astype(int)-x['policies'][i,0,:size])<=1)
    assert a[:,:size//2].min()>=1 and a.max()<=8
    assert (119296+cost[a].sum(1)<=16384+4096*x['n'][i]).all()
    assert z['sha'][i,0]==x['sha'][i,3] and z['sha'][i,-1]==s['sha'][i,0]
    hashes.update(z['sha'][i])
    T=x['T'][i]; raw=x['cond'][i,0,3]
    cf=z['cond'][i]
    assert np.all(cf[:,:,0]==raw[None,:,0])
    p=raw.prod(-1)
    q=p/p.sum()
    actual=cf.prod(-1); actual/=actual.sum(1,keepdims=True)
    # Independently derive the top four prefixes by path probability aggregation.
    mask=np.zeros_like(raw,dtype=bool)
    for j in range(1,7):
        unique,idx=np.unique(T[:,:j],axis=0,return_inverse=True)
        idx=idx.ravel()
        weights=np.bincount(idx,weights=p)
        keep=np.argsort(-weights,kind='stable')[:4]
        mask[:,j]=np.isin(idx,keep)
    work=np.where(mask[None],cf,raw[None])
    pred=work.prod(-1); pred/=pred.sum(1,keepdims=True)
    np.testing.assert_allclose(pred,w['hyp'][i,2],atol=1e-13)
    # All non-probed candidate entries can be destroyed without affecting decisions.
    blank=cf.copy();blank[:,~mask]=np.nan
    codes,_,_=predict(T,raw,mask,blank[:,mask])
    assert np.array_equal(codes,w['ids'][i,2])
    valid+=1
    D,A,G=geometry(T)
    def risk(U,distance):
        out=np.zeros(len(U))
        for d in distance:
            out+=np.sqrt(np.maximum(0,-((U@d)*U).sum(1)))
        return out/len(distance)
    physical=risk(pred-q,D.transpose(2,0,1))
    kl=np.sum(q*np.log(q/pred),axis=-1)
    np.testing.assert_allclose(physical,w['scores'][i,2,0],rtol=1e-9,atol=1e-13)
    assert np.argmin(physical)==codes[0] and np.argmin(kl)==codes[1]
    xyz=x['xyz'][i]
    truth=risk(actual-q,[np.sqrt(((u[:,None]-u[None,:])**2).sum(-1)) for u in xyz])
    for j in range(16):
        rec=meas[i*16+j]
        assert name==rec['state'] and j==int(rec['mask'])
        error.append(abs(truth[j]-float(rec['physical'])))
    gap.append(truth[codes[1]]-truth[codes[0]])
assert max(error)<1.e-11 and len(hashes)==1152
r=next(a for a in csv.DictReader((root/'pairs.csv').open()) if a['k']=='4' and a['method']=='physical' and a['against']=='KL')
assert abs(float(r['delta'])-np.mean(gap))<1.e-12
print('Distinct packet hashes',len(hashes),'masked decision checks',valid,'max energy discrepancy',max(error))
print('Mean gain, independent computation',np.mean(gap))
