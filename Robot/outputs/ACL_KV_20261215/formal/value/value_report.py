"""Match all later-frame identities, supports and byte charges against the original holdout before reporting."""
from stats import *
out=Path('../../outputs/ACL_KV_20261215/formal/value')
z=P/'zarchive';a=z/'late';p=z/'value'
def save(name,rows):
    f=out/(name+'.csv');tmp=f.with_suffix('.part')
    with tmp.open('w') as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    tmp.replace(f)
def check(root,filename,total):
    lines=(root/filename).read_text().splitlines()
    assert len(lines)==total
    for line in lines:
        h,f=line.split()
        t=z/Path(f).relative_to(P) if f.startswith('formal/')else root/f
        assert sha(t)==h
def main():
    check(a,'scenes.sha',2000);check(a,'raw.sha',4000);check(p,'eval.sha',2000)
    mark=sha(p/'freeze.sha')
    four=json.loads((P/'value_plan.json').read_text())['four']
    rows=[];internal=[];names=[]
    for i,uid in enumerate(probes):
        f=uid+'.npz'
        m=load(a/'panel'/f);k=load(p/'eval'/f);t=load(a/'response'/f)
        assert sha(a/'panel'/f)==k['source']==t['source'] and k['uid']==uid and k['freeze']==mark
        assert np.array_equal(m['seq'],t['seq']) and m['source']==sha(a/'inputs'/f)
        assert np.array_equal(k['base'],m['casts'][0,[0,3]]) and np.array_equal(m['p'],m['casts'][1:,3])
        assert list(k['methods'])==four+['WF4','Correct4','Refined4','Value4','Refined3','Value3']
        methods=list(m['labels'])+list(k['methods'])
        if i==0:names=methods
        assert names==methods and len(set(names))==len(names)==17+len(four)
        cost=np.concatenate([m['metrics'][:,0],k['cost']])
        laws=np.concatenate([m['casts'][:,[0,3]],k['values']],axis=0)
        y,q=events(laws)
        kl=(y[0]*np.log(y[0].clip(1.e-100)/y[1:].clip(1.e-100))).sum(-1)
        err=norm(t['x'],q[1:,1]-q[0,1])
        assert np.isfinite(err).all() and np.isfinite(kl).all()
        for j,name in enumerate(names):
            assert 16*cost[j]==int(name[-1])*int(m['full'])
            rows.append(dict(uid=uid,method=name,cache_bytes=int(cost[j]),kl=kl[j,1],kl_F=kl[j,0],error=err[j]))
        for b,item in zip([4,3],k['stats']):
            v=item.sum(1);target=v[:,1:3].sum(1)
            assert target[1]<=target[0]*1.0001+1.e-8
            internal.append(dict(uid=uid,bpe=b,changed=v[1,3]/(32*32*256*128),mse_change=v[1,0]/v[0,0]-1,context_gain=1-v[1,1]/v[0,1],proxy_gain=1-target[1]/target[0]))
    rng=np.random.default_rng(20261221);ix=np.concatenate([rng.integers(i,i+10,(10000,10)) for i in range(0,40,10)],1)
    comparisons=[];ends=[];summary=[]
    for bit in ['4','3']:
        for metric in ['kl','kl_F','error']:
            method='Value'+bit;group=[]
            def val(m):return np.array([r[metric]for r in rows if r['method']==m])
            y=val(method)
            for name in names:
                if not name.endswith(bit):continue
                x=val(name);assert len(x)==2000
                summary.append(dict(method=name,metric=metric,mean=x.mean(),**dict(zip(suites,x.reshape(4,500).mean(1)))))
                if name==method:continue
                task=np.stack([x,y],1).reshape(40,50,2).mean(1)
                r,c=task[ix].mean(1).T
                lo,hi,ll,hh=np.quantile(r-c,[.025,.975,.0125,.9875])
                gl,gh=np.quantile(1-c/r,[.025,.975]);lower=np.quantile(.8*r-c,.0125)
                it=dict(method=method,metric=metric,baseline=name,candidate=y.mean(),ref=x.mean(),gain=1-y.mean()/x.mean(),gain_lo95=gl,gain_hi95=gh,delta=(x-y).mean(),lo95=lo,hi95=hi,lo975=ll,hi975=hh,margin_lower=lower,wins=int((x>y).sum()),ties=int((x==y).sum()),losses=int((x<y).sum()),tasks_better=int((task[:,0]>task[:,1]).sum()))
                comparisons.append(it);group.append(it)
            ends.append(dict(**min(group,key=lambda t:t['ref']),primary=(metric=='kl'),all_better=min(t['lo975'] for t in group)>0,over20=min(t['margin_lower']for t in group)>0))
    for name,data in [('states',rows),('summary',ends),('comparisons',comparisons),('by_suite',summary),('signals',internal)]:save(name,data)
if __name__=='__main__':main()
