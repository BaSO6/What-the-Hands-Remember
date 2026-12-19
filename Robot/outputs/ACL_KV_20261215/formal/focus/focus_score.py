"""Audit exactly four complete controllers with matching identities, cost and termination."""
from stats import *
from plus_stats import arms,limits
import collections
base=P/'records';S=P/'forensics';H=P/'harchive';Z=P/'zarchive';R=P/'recover'
dest=Path('../../outputs/ACL_KV_20261215/formal/focus')
spec=json.loads((P/'focus.json').read_text())
extra=json.loads((P/'plus.json').read_text())['arms']
methods=spec['arms']
def save(name,rows):
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/(name+'.csv');tmp=f.with_suffix('.part')
    with tmp.open('w')as out:
        wr=csv.DictWriter(out,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    tmp.replace(f)
def bits(m):return 16 if m=='full' else (4 if m in arms else int(m[-1]))
def manifest(folder,pattern):
    d={}
    for line in (folder/pattern).read_text().splitlines():
        h,f=line.split()
        if folder==Z and not f.startswith('corr/closed/'):continue
        assert f not in d
        d[f]=h
    return d
def inputs():
    out={}
    for uid in probes:
        r=load(S/'scene'/(uid+'.npz'));k=load(S/'panel'/(uid+'.npz'))
        out[uid]=([int(uid[-2:]),str(r['initial']),str(r['image_sha']),str(r['body'])],r['state'],str(r['lang']),int(k['full']))
    return out
def check(path,hash0,m,s,t,g,rec,old):
    assert sha(path)==hash0
    r=json.loads(path.read_bytes())
    assert (r['suite'],r['task'],r['group'],r['method'])==(s,t,g,m)
    assert len(r['history'])==len(r['init'])==len(r['states'])==len(r['success'])==len(r['steps'])==10
    ticks=len(r['seconds']);delay=np.array(r['seconds'])
    assert ticks==len(r['cost'])==max(r['steps']) and len(set(r['cost']))==1
    assert np.isfinite(delay).all() and delay.min()>0 and 0<delay.sum()<=r['wall'] and r['peak']>0
    items=[]
    for j,h in enumerate(r['history']):
        i=g*10+j;uid=f'{s}_{t}_{i:02}';initial,state,language,size=rec[uid]
        assert initial==r['init'][j] and language==r['language']
        assert np.allclose(r['states'][j],state,atol=1.e-10,rtol=0)
        assert r['cost'][0]*16==size*bits(m)
        assert len(h)==r['steps'][j]<=limits[s] and h[-1][3]==r['success'][j]
        assert not any(o[3] for o in h[:-1]) and (h[-1][3] or len(h)==limits[s])
        assert all(len(o[0])==len(o[1])==7 and len(o[4])==3 for o in h)
        assert np.isfinite([a+b+[c]+e for a,b,c,d,e in h]).all()
        item=dict(uid=uid,method=m,suite=s,task=t,episode=i,success=int(r['success'][j]),steps=len(h),cache_bytes=r['cost'][0],bpe=bits(m),first_ids=' '.join(map(str,h[0][0])))
        assert len(item["first_ids"].split())==7
        items.append(item)
    info=dict(batch=path.stem,method=m,suite=s,task=t,group=g,bpe=bits(m),cache_bytes=r['cost'][0],ticks=ticks,peak_bytes=r['peak'],wall_s=r['wall'],p50_ms=np.median(delay)*1000,p95_ms=np.quantile(delay,.95)*1000,hash=hash0)
    return items,info,delay
def main():
    assert (P/'focus_archive/ready').is_file()
    sources={H:manifest(P/'focus_archive','hw.sha'),Z:manifest(Z,'saved.sha'),R:manifest(R,'results.sha')}
    assert sum(1 for f in sources[Z] if f.endswith('_Correct3.json'))==196
    assert set(sources[R])=={f'closed/10_9_{i}_Correct3.json' for i in [1,2,3,4]}
    assert all('corr/'+f not in sources[Z] for f in sources[R])
    rec=inputs();old={}
    ok={};perf=[];hist=[];episodes=[];rates=[]
    for m in methods:
        folder,sub=(H,'closed')if m in arms else ((H,'extra_closed') if m in extra else (Z,'corr/closed'))
        times=[];current=[];batches=[]
        for s,t,g in itertools.product(suites,range(10),range(5)):
            rel=f'{sub}/{s}_{t}_{g}_{m}.json'
            where=folder
            if (m,s,t)==('Correct3','10',9) and g>0:
                where=R;rel=f'closed/10_9_{g}_Correct3.json'
            ls,b,sec=check(where/rel,sources[where][rel],m,s,t,g,rec,old)
            b['device_host']='Zenith' if where==Z or m=='WF3' and s in ['spatial','object'] else 'Huawei'
            b['recovered']=int(where==R)
            current.extend(ls);batches.append(b);times.extend(sec)
        assert [r['uid']for r in current]==probes
        episodes.extend(current);hist.extend(batches)
        ok[m]=np.array([r['success'] for r in current],dtype=int)
        for s in ['all',*suites]:
            ys=[r['success']for r in current if s=='all'or r['suite']==s]
            rates.append(dict(method=m,suite=s,n=len(ys),hits=sum(ys),rate=np.mean(ys)))
        perf.append(dict(method=m,bpe=bits(m),n_batches=len(batches),ticks=len(times),cache_mean_bytes=np.mean([r['cache_bytes']for r in batches]),cache_min_bytes=min(r['cache_bytes']for r in batches),cache_max_bytes=max(r['cache_bytes']for r in batches),peak_max_bytes=max(r['peak_bytes']for r in batches),p50_ms=np.median(times)*1000,p95_ms=np.quantile(times,.95)*1000,wall_sum_s=sum(r['wall_s']for r in batches)))
        print('verified',m,len(current),flush=True)
    assert len(episodes)==8000 and len(hist)==800 and len({(r['uid'],r['method']) for r in episodes})==8000
    sample={(r['uid'],r['method']):r for r in episodes}
    start=[]
    for uid in probes:
        items=[sample[uid,m]for m in methods]
        assert len(set(r['first_ids'].split()[0] for r in items))==1
        assert len(set(r['cache_bytes'] for r in items[1:]))==1 and items[1]['cache_bytes']*16==items[0]['cache_bytes']*3
        start.append(dict(uid=uid,**{m:sample[uid,m]['success'] for m in methods}))
    rng=np.random.default_rng(20261217)
    ix=np.concatenate([rng.integers(i,i+10,(10000,10))for i in range(0,40,10)],1)
    pairs=[];tasks=[]
    for other in methods[:-1]:
        d=ok['Correct3']-ok[other]
        effect=d.reshape(40,50).mean(1);dist=effect[ix].mean(1)
        lo,hi,ll,hh=np.quantile(dist,[.025,.975,.0125,.9875])
        pairs.append(dict(method='Correct3',reference=other,delta=d.mean(),low95=lo,high95=hi,low975=ll,high975=hh,wins=sum(d>0),losses=sum(d<0),ties=sum(d==0),**dict(zip(suites,effect.reshape(4,10).mean(1)))))
    for i in range(40):
        tasks.append(dict(suite=suites[i//10],task=i%10,**{m:ok[m][i*50:i*50+50].sum()for m in methods}))
    for tag,items in [('rates',rates),('episodes',episodes),('batches',hist),('timings',perf),('paired',pairs),('decisions',start),('tasks',tasks)]:save(tag,items)
    (dest/'results.sha').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in sorted(dest.glob('*.csv'))))
    print('paired and verified',len(episodes),flush=True)
if __name__=='__main__':main()
