"""Verify all development endpoints and reproduce the independent ranking."""
from stats import *
p=P/'focus_archive/dev'
out=Path('../../outputs/ACL_KV_20261215/formal/focus')
def save(name,ls):
    with (out/(name+'.csv')).open('w')as h:
        w=csv.DictWriter(h,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
rows=[];summary=[];checks=[]
for s,t,i in itertools.product(suites,range(10),[2,3]):
    f=f'{s}_{t}_{i}.npz'
    a=load(p/'development'/f);b=load(P/'tile_cache/tuning'/f)
    names=a['labels'].tolist()
    assert names==['KIVI3','KVQuant3','KVTuner3','RateQuant3','KFirst3','WF3','Correct3']
    v,q=events(np.stack([a['base'],*a['p']]))
    kl=(v[0]*np.log(v[0].clip(1.e-100)/v[1:].clip(1.e-100))).sum(-1)
    assert np.allclose(kl,a['kl'],rtol=1.e-9,atol=1.e-10)
    assert np.array_equal(a['base'],b['base'][3])
    for j,k in enumerate(names):
        assert a['cost'][j]*16==3*int(a['full'])
        if j>=5:
            h=b['labels'].tolist().index('WF_0_3'if j==5 else 'WF_100_3')
            assert np.array_equal(a['p'][j],b['probs'][h,3])
        rows.append(dict(uid=f[:-4],suite=s,task=t,method=k,kl=kl[j],error=a['err'][j],bytes=a['cost'][j]))
rng=np.random.default_rng(20261217)
ix=np.concatenate([rng.integers(i,i+10,(10000,10))for i in range(0,40,10)],1)
for key in ['kl','error']:
    def vec(k):return np.array([r[key] for r in rows if r['method']==k]).reshape(40,2).mean(1)
    for name in names:
        x=vec(name)
        summary.append(dict(metric=key,method=name,mean=x.mean(),**dict(zip(suites,x.reshape(4,10).mean(1)))))
        for focal in ['Correct3','KVQuant3']:
            if name==focal:continue
            y=vec(focal);u=x[ix].mean(1);v=y[ix].mean(1)
            lo,hi=np.quantile(u-v,[.025,.975])
            checks.append(dict(metric=key,method=focal,ref=name,observed=y.mean(),benchmark=x.mean(),gain=1-y.mean()/x.mean(),difference=x.mean()-y.mean(),lo=lo,hi=hi,task_wins=(x>y).sum()))
save('development',rows);save('development_means',summary);save('development_diff',checks)
for row in summary:print(row['metric'],row['method'],row['mean'])
