"""DESCRIPTIVE only. Uses archived development/past splits, never new scoring cohorts.

Probe order has no causal meaning here because each attempt is reset. We test
what changes under disturbed labels and when a different reader is allowed to
learn to use an unlabelled bag. A large test-only shift is not a lower bound.
"""
import csv,json,itertools
from pathlib import Path
import numpy as np
from memory import read
from action_model import Reader,geometry,canonical

groups=('legacy','design','tuning')
def load(name):
    assert name in ('dev',)+groups
    return read(f'data/{name}.npz'),np.load(f'data/{name}_y.npz')['y'].astype(float)

def restrict(h,mask):
    # Always retain original initial position. Only dynamic groups are removed.
    a,x=h;x=x.copy()
    if mask[0]=='0':x[:,:,:,4:6]=0.
    if mask[1]=='0':x[:,:,:,3]=0.
    if mask[2]=='0':x[:,:,:,8:]=x[:,:,0:1,8:]
    return a,x

def bag(h,method):
    a,x=canonical(h)
    n=len(a)
    if method=='rotate':return a,x[:,[1,2,3,0]]
    if method=='sort_gap':
        # The four protocol action IDs remain known, but their links to responses are removed.
        # Use no action ID or historical gripper coordinates in the response ordering.
        # Sort by observed aperture, then remaining used channels for invariant tie handling.
        j=x[:,:,:,3:].reshape(n,4,-1)
        order=np.lexsort([j[:,:,k] for k in reversed(range(j.shape[2]))]+[-x[:,:,3,3]],axis=1)
        return a,x[np.arange(n)[:,None],order]
    if method=='average':
        # Symmetric pooled sequence. This retains a mean signal, not the four traces.
        return a,np.broadcast_to(x.mean(1,keepdims=True),x.shape).copy()
    raise KeyError(method)

def rowsplit(t,y):
    a,x=t
    hist=np.take_along_axis(y,a,1).any(1)
    return dict(all=np.ones(len(y),bool),failed=~hist,prior=hist)

def one(s):
    t,y=load('dev')
    h,z=load(s)
    trained=Reader().fit(t,y)
    full=trained.choose(h)
    rr={'full':full,'drop_response':Reader(I=False).fit(t,y).choose(h)}
    for mask in itertools.product('01',repeat=3):
        name=''.join(mask)
        rr[name]=trained.choose(h) if name=='111' else Reader().fit(restrict(t,name),y).choose(restrict(h,name))
    for meth in ('rotate','sort_gap','average'):
        hh=bag(h,meth);tt=bag(t,meth)
        rr['shift_'+meth]=trained.choose(hh)
        rr['fit_'+meth]=Reader().fit(tt,y).choose(hh)
    # Stronger bag rule: the score average is independent of which reading is attached to which ID.
    a,x=canonical(h);sumq=np.zeros((len(a),15));flips=np.zeros(len(a),bool);sw=np.zeros(len(a),bool)
    i=np.arange(len(z))
    for p in itertools.permutations(range(4)):
        q=trained.scores((a,x[:,p]))[1][0]
        sumq+=q
        flips|=q.argmax(1)!=full
        sw|=z[i,q.argmax(1)]!=z[i,full]
    rr['bag_all24_average']=np.round(sumq/24,10).argmax(1)
    # Correct labels but different recording order.
    assert np.array_equal(trained.choose((a[:,::-1],x[:,::-1])),full)
    # Compensating asymmetry: when the inverse is omitted, all these orderings are equivalent.
    r=Reader(I=False).fit(t,y)
    assert np.array_equal(r.choose(bag(h,'rotate')),rr['drop_response'])
    out={}
    for group,subset in rowsplit(h,z).items():
        n=int(subset.sum())
        w={k:z[i,u].astype(bool) for k,u in rr.items()}
        counts={k:int((v&subset).sum()) for k,v in w.items()}
        stats={}
        for j,name in enumerate(['tactile','aperture','rgb_motion']):
            changes=[]
            for order in itertools.permutations(range(3)):
                active=order[:order.index(j)]
                m=[str(int(k in active)) for k in range(3)]
                u=counts[''.join(m)];m[j]='1'
                changes.append(counts[''.join(m)]-u)
            stats[name]=dict(mean_success_delta=round(float(np.mean(changes)),4),
                  mean_pp=round(100*float(np.mean(changes))/n,4),order_min=min(changes),order_max=max(changes))
        out[group]=dict(n=n,counts=counts,sensor_shapley=stats,
               response_relabel_changes_action=int((flips&subset).sum()),response_relabel_changes_result=int((sw&subset).sum()),
               full_loss_when_relabelled={k:int((w['full']&~w[k]&subset).sum()) for k in w},
               full_gain_when_relabelled={k:int((~w['full']&w[k]&subset).sum()) for k in w})
    return out

if __name__=='__main__':
    path=Path('development')
    for s in groups:
        f=path/('sensor_'+s+'.json')
        d=one(s)
        f.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
        print(s,d['all']['n'], d['all']['counts'],flush=True)
