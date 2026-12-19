"""Exact four-factor decomposition of conditional table probabilities."""
from menu_score import *
from stats import pair,store
import sys
def collect():
    z=dict(np.load(root/'census.npz'))
    T=np.load(root/'reference.npz')['T']
    ps=[]
    for i,n in enumerate(z['name']):
        u=np.load(Path('work/revision4/runs')/n/'controlled.npz')
        assert n==u['name'] and np.array_equal(u['sha'],z['sha'][i]) and np.array_equal(u['T'],T[i])
        vals=u['cond'].prod(-1)
        assert np.isfinite(vals).all() and vals.min()>0 and vals.sum(-1).max()<1+1.e-12
        ps.append(vals)
    np.savez_compressed(root/'controlled.npz',p=ps,name=z['name'],sha=z['sha'])
def run():
    z=dict(np.load(root/'census.npz'))
    u=np.load(root/'controlled.npz')
    assert np.array_equal(u['sha'],z['sha']) and np.array_equal(u['name'],z['name'])
    x=dict(np.load(root.parent/'exchange/data/evidence.npz'))
    b=dict(np.load(root.parent/'exchange/data/swaps.npz'))
    p=np.concatenate([u['p'],z['cond'].prod(-1)[:,:,None]],axis=2)
    np.testing.assert_allclose(p[:,0],x['cond'][:,4].prod(-1),rtol=1e-11,atol=1e-15)
    np.testing.assert_allclose(p[:,-1],b['cond'][:,0].prod(-1),rtol=1e-11,atol=1e-15)
    q=normalize(p)
    ref=normalize(x['cond'][:,0].prod(-1))
    bit=np.array([[(m>>i)&1 for i in range(4)] for m in range(16)])
    H=(-1.)**(bit@bit.T)
    order=bit.sum(1)
    assert np.array_equal(H@H.T,16*np.eye(16))
    coef=np.einsum('tm,nmka->ntka',H,q)/16
    np.testing.assert_allclose(np.einsum('mt,ntka->nmka',H.T,coef),q,atol=1e-13)
    # Independent least-squares projection with an intercept.
    X=np.column_stack([np.ones(16),bit])
    obs=q.transpose(1,0,2,3).reshape(16,-1)
    residual=obs-X@np.linalg.lstsq(X,obs,rcond=None)[0]
    left=(residual.reshape(16,len(q),4,-1)**2).sum((0,-1))/16
    energy2=np.sum(coef**2,-1)
    np.testing.assert_allclose(left,energy2[:,order>=2].sum(1),atol=1e-20,rtol=1e-7)
    sqKL=(coef**2/ref[:,None]).sum(-1)
    sqD=[]
    for arr,pos in zip(coef,x['xyz']):
        D=distances(pos.transpose(1,0,2)).mean(-1)
        e=-np.einsum('tki,ij,tkj->tk',arr,D,arr)
        assert e[1:].min()>-1e-11
        sqD.append(e.clip(0))
    rows=[];comparisons=[]
    for label,E in [('Euclidean',energy2),('localKL',sqKL),('position',np.array(sqD))]:
        power=np.stack([E[:,order==s].sum(1) for s in [1,2,3,4]],axis=-1)
        total=power.sum(-1)
        assert total.min()>0
        share=power[:,:,1:].sum(-1)/total
        print(label,'means',share.mean(0),'medians',np.median(share,axis=0),'pooled',power[:,:,1:].sum(axis=(0,2))/total.sum(0))
        for i,n in enumerate(z['name']):
            for j,mode in enumerate('FRCN'):
                rows.append(dict(state=n,task=x['task'][i],norm=label,path=mode,share=share[i,j],total=total[i,j],
                                 **{'degree'+str(k+1):pw for k,pw in enumerate(power[i,j])}))
        for j,k in [(0,1),(2,1),(0,3),(0,2)]:
            comparisons.append(dict(norm=label,path='FRCN'[j],vs='FRCN'[k],**pair(share[:,j],share[:,k],x['task'])))
    store(root/'factorial.csv',rows)
    store(root/'factorial_pairs.csv',comparisons)
if __name__=='__main__':
    if '--collect' in sys.argv:collect()
    run()
