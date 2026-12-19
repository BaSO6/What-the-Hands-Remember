"""Score the committed IDs against complete native candidate trees and existing physical labels."""
from menu_score import *
from stats import pair,store
def run():
    sel=dict(np.load(root/'selected.npz'))
    ids=sel['ids']
    assert ids.shape==(72,4,5)
    z=dict(np.load(root.parent/'analysis/panel.npz'))
    r=dict(np.load(root/'reference.npz'))
    a=dict(np.load(root/'census.npz'))
    assert np.array_equal(r['T'],z['tokens']) and np.array_equal(r['name'],a['name'])
    np.testing.assert_allclose(r['raw'],z['cond'][:,3,0],rtol=1e-12,atol=1e-14)
    p=r['raw'].prod(-1)
    v=a['cond'].prod(-1)
    m=v.sum(-1)
    assert m.min()>0 and m.max()<=1+1e-12
    q=normalize(p);h=normalize(v)
    kl=(q[:,None]*np.log(q[:,None]/h)).sum(-1)
    tv=.5*(abs(p[:,None]-v).sum(-1)+abs(m-p.sum(-1,keepdims=True)))
    acts=a['greedy']
    ref=z['greedy'][:,3,0]
    complete=(acts>=0).all(-1)&(ref[:,None]>=0).all(-1)
    same=(acts==ref[:,None]).all(-1)&complete
    x=z['xyz'].transpose(0,2,1,3)
    physical=np.stack([energy(hh-qq,distances(xx)) for xx,hh,qq in zip(x,h,q)])
    best=physical.min(-1)
    assert np.isfinite(physical).all() and np.isfinite(kl).all()
    row=np.arange(72)
    metrics=dict(physical=physical,KL=kl,TV97=tv,mass=m,same=same,complete=complete)
    records=[dict(state=r['name'][i],mask=j,**{key:value[i,j] for key,value in metrics.items()}) for i in row for j in range(16)]
    store(root/'census.csv',records)
    results=[];pairs=[];means=[];frontier=[]
    for b,k in enumerate([1,2,4,96]):
        tv_error=.5*abs(h-sel['hyp'][:,b]).sum(-1)
        upper=sel['bounds'][:,b]
        assert (tv_error<=upper+1e-12).all()
        probes=sel['reads'][:,b]
        frontier.append(dict(k=k,mean_reads=probes.mean(),max_reads=probes.max(),full_ratio=probes.sum()/sel['reads'][:,3].sum(),
            median_bound=np.median(upper),median_actual=np.median(tv_error),largest_violation=(tv_error-upper).max()))
        codes={key:ids[:,b,j] for j,key in enumerate(names)}
        codes.update(start=np.zeros(72,int),end=np.full(72,15,int),oracle=physical.argmin(1))
        scores={}
        for key,ix in codes.items():
            score=physical[row,ix]
            scores[key]=score
            for i,l in enumerate(ix):
                results.append(dict(state=r['name'][i],task=z['tasks'][i],k=k,score=key,mask=l,reads=probes[i],sha=a['sha'][i,l],
                    **{name:val[i,l] for name,val in metrics.items()}))
            means.append(dict(k=k,score=key,**{name:val[row,ix].mean() for name,val in metrics.items()},
                    excess=(score-best).mean(),hits=(score==best).sum(),interior=((ix>0)&(ix<15)).sum()))
        scores['menu_mean']=physical.mean(1)
        for target in names:
            for other in scores:
                if other==target:continue
                pairs.append(dict(k=k,method=target,against=other,**pair(scores[target],scores[other],z['tasks'])))
        print(k,'prefixes',round(probes.mean(),2),'costs x1000',[(name,round(float(cost.mean())*1000,4)) for name,cost in scores.items()])
    store(root/'states.csv',results)
    store(root/'means.csv',means)
    store(root/'pairs.csv',pairs)
    store(root/'frontier.csv',frontier)
    for a in pairs:
        if a['k']==4 and a['method']=='physical':
            print(a['against'],*[round(float(a[k]),4) for k in ['reduction','wins','ties','losses','tasks']],*[round(a[k]*1000,5) for k in ['delta','lo','hi','worst_LOTO','omit_two']])
if __name__=='__main__':run()
