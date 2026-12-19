"""Offline read-only validation; --export saves the verified endpoints after plans are sealed."""
from pathlib import Path
import os, csv, io, json, sys, argparse, hashlib, collections
import numpy as np
from combine import sha,rows
def sig(t):return hashlib.sha256(t.tobytes()).hexdigest()
def stats(tr):
    assert tr.shape==(2480,25) and np.isfinite(tr).all()
    p=tr[:,:9].reshape(-1,3,3)
    delta=(p-p[0])*1000
    moves=np.linalg.norm(delta,axis=2).max(axis=0)
    angles=np.degrees(np.arccos(np.clip(tr[:,9:12],-1,1)))
    forces=tr[:,12:18].reshape(-1,3,2)
    ok=[]
    for k in range(3):
        h=delta[-300:,k,2];j=[v for v in range(3)if v!=k]
        ok.append(int(h.min()>=60 and np.ptp(h)<=3 and angles[-300:,k].max()<15
            and forces[-300:,k].min()>=.2 and moves[j].max()<=2
            and angles[:,j].max()<2 and forces[:,j].max()<.2))
    return ok,moves,angles,forces
def verify(split,export=False):
    assert __debug__
    dev=split=='dev'
    n,workers,seed=(12,4,1912202642)if dev else (384,8,1912202781)
    base=Path(split);dest=base if dev else Path('.')
    for row in Path('locked.sha256').read_text().splitlines():
        h,f=row.split('  ',1);assert sha(Path(f))==h
    for f,h in json.loads((base/'seal.json').read_text()).items():
        assert sha(Path(f))==h, f
    public=rows(dest/'public.jsonl')
    assert len(public)==n==len(set(x['physical_id']for x in public))
    assert [x['scene']for x in public]==list(range(n))
    assert not dev
    prev={x['physical_id']for f in ('../dev/public.jsonl','../public.jsonl')for x in rows(Path(f))}
    assert len(prev)==204 and not {x['physical_id']for x in public}&prev
    tab=[];miss_motion=[];miss_force=[];branches=[];starts={};nlimit=0
    modes=collections.Counter();dist_orders=collections.Counter();overlap=0;matched=[0,0];totals=[0,0];clipped=[]
    slot=[0]*3;actual=[];other_motion=[];variants=collections.Counter();support=set()
    for b in range(workers):
        part=base/f'part{b}';priv=part/'private'
        for x in rows(part/'sealed.jsonl'):assert sha(part/x['file'])==x['hash']
        assert rows(part/'public.jsonl')==public[b::workers]
        meta=json.loads((priv/'meta.json').read_text())
        assert (meta['seed'],meta['n'],meta['workers'],meta['worker'])==(seed,n,workers,b)
        assert all(sha(Path(f))==h for f,h in meta['sources'].items())
        hist=rows(priv/'history.jsonl')
        cp=np.load(priv/'checkpoints.npy')
        init=np.load(priv/'before_history.npy')
        assert len(hist)==len(cp)==len(init)==len(public[b::workers])
        hist_tr=np.load(priv/'histories.npz')
        for h,q,o in zip(hist,cp,init):
            i=h['scene'];s=public[i]
            assert i%workers==b and i not in starts
            starts[i]=sig(o)
            assert h['physical_id']==s['physical_id']==sig(q)==h['stats'][-1]['end']
            rng,jitter,order,height=[np.random.default_rng(x)for x in np.random.SeedSequence([seed,i]).spawn(4)]
            assert h['dirs']==rng.integers(2,size=3).tolist()
            attempts=order.permutation(3).tolist()
            assert [r['k']for r in h['stats']]==attempts
            assert [r['h']for r in h['stats']]==height.permutation(3).tolist()
            assert [x['slot']for x in s['history']]==attempts
            modes[''.join(map(str,attempts))]+=1
            variants[''.join(map(str,h['dirs']))]+=1
            ranking=lambda field:tuple(x['slot']for x in sorted(s['history'],key=lambda e:abs(e[field])))
            dist_orders[''.join(map(str,ranking('distance_mm')))]+=1
            overlap+=int(ranking('distance_mm')==ranking('signed_mm'))
            for a,r in zip(s['history'],h['stats']):
                k=r['k'];tr=hist_tr[f'{i}_{k}']
                assert sig(tr)==r['trace']
                ok,mv,angle,force=stats(tr)
                assert not any(ok) and mv.max()<.05 and force.max()==0 and tr[:,21].min()<.04 and tr[-1,21]>.075
                v=(tr[:,22:25]-tr[:,18:21])*1e3;ds=np.linalg.norm(v,axis=1);j=int(np.argmin(ds))
                assert round(float(v[j,1]),4)==a['signed_mm'] and round(float(ds[j]),4)==a['distance_mm']
                assert int(a['signed_mm']>0)==h['dirs'][k]
                miss_motion.append(float(mv.max()));miss_force.append(float(force.max()))
            assert all(len({abs(r[key])for r in s['history']})==3 for key in ('signed_mm','distance_mm'))
        hist_tr.close()
        results=rows(priv/'results.jsonl');assert len(results)==6*len(hist)
        for r in results:
            x=r['result'];i=x['scene'];a=x['action'];k=a//2
            assert (i,a)not in support and i%workers==b and 0<=a<6
            support.add((i,a))
            assert public[i]['physical_id']==x['physical_id'] and x['slot']==k and x['direction']==a%2
            with np.load(priv/f'traces{i}.npz')as data:tr=data[str(a)]
            assert sig(tr)==r['trace']
            ok,mv,angle,force=stats(tr)
            assert ok[k]==x['success'] and ok==[x[f'success{j}'] for j in range(3)]
            tab.append(x)
            correct=int(int(next(a['signed_mm'] for a in public[i]['history'] if a['slot']==k)>0)==x['direction'])
            totals[correct]+=1;matched[correct]+=ok[k]
            slot[k]+=ok[k]
            actual.append(sum(ok)-ok[k]);other_motion.append(float(np.delete(mv,k).max()))
            if r['limit']:clipped.append((i,a,r['limit']))
    assert len(starts)==len(set(starts.values()))==n and len(tab)==6*n and totals==[3*n,3*n]
    tab.sort(key=lambda x:(x['scene'],x['action']))
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(tab[0]),lineterminator='\n')
    w.writeheader();w.writerows(tab)
    data=f.getvalue().encode()
    def output(fname,buffer):
        p=dest/fname
        if export and not p.exists():
            t=p.with_suffix('.tmp');t.write_bytes(buffer);t.replace(p)
        assert p.read_bytes()==buffer,p
    result=dict(scenes=n,history_failures=len(miss_motion),max_history_motion_mm=max(miss_motion),max_history_finger_force_N=max(miss_force),
                order_counts=modes,distance_order_counts=dist_orders,absolute_error_and_distance_same_order=overlap,
                pattern_counts=variants,branch_count=len(tab),direction_correct=matched[1],direction_wrong=matched[0],
                n_each_direction=totals[1],successes_by_slot=slot,unintended_lifts=sum(actual),
                greatest_other_motion_mm=max(other_motion),limit_events=clipped,public_sha256=sha(dest/'public.jsonl'),
                seal_sha256=sha(base/'seal.json'),endpoints_sha256=hashlib.sha256(data).hexdigest())
    output('endpoints.csv',data)
    output('physics.json',(json.dumps(result,sort_keys=True,indent=2)+'\n').encode())
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    a=argparse.ArgumentParser()
    a.add_argument('split',choices=['formal'])
    a.add_argument('--export',action='store_true')
    opt=a.parse_args()
    verify(opt.split,opt.export)
