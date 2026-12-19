"""Reconstruct all endpoint labels from private raw traces. Run in phys/ after freezing decisions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,sys,json,os,hashlib
import numpy as np
from combine import public,sensors,parts,sha,get,check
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
def one(w):
    p=parts()[w];private=p/'private'
    meta=get(private/'meta.json')
    assert meta['seed']==202612198 and meta['worker']==w and all(sha(Path(f))==v for f,v in meta['sources'].items())
    check(p/'branches.lock')
    labels=[];ids=[];limits=[];drift=[];displace=[];offsets=[];hashes=[]
    Y=np.load(p/'sensors.npy')
    base=np.array([-.18,0.,.18])
    for ii,row in enumerate(get(p/'public.json')):
        i=row['scene'];assert w+24*ii==i
        rng,_,order,heights=[np.random.default_rng(x)for x in np.random.SeedSequence([202612198,i]).spawn(4)]
        dirs=rng.integers(2,size=3)
        plan=list(zip(order.permutation(3),heights.permutation(3)))
        hs=get(private/f'h{i}.json')
        assert len(hs)==3
        with np.load(private/f'h{i}.npz')as ar:
            assert sig(ar['state'])==row['physical_id']==hs[-1]['end']
            ids.append(sig(ar['init']))
            for x,h,(k,j) in zip(row['history'],hs,plan):
                assert x['slot']==h['k']==k and j==h['h']
                tr=ar[str(k)];assert sig(tr)==h['trace']
                ok,mv,ag,fo=stats(tr)
                assert not any(ok) and mv.max()<.05 and fo.max()==0 and tr[:,21].min()<.04 and tr[-1,21]>.075
                displace.append(float(mv.max()))
                dv=(tr[:,22:25]-tr[:,18:21])*1e3;ds=np.linalg.norm(dv,axis=1);b=int(ds.argmin())
                assert x['signed_mm']==round(float(dv[b,1]),4)and x['distance_mm']==round(float(ds[b]),4)and int(x['signed_mm']>0)==dirs[k]
        with np.load(private/f'c{i}.npz')as ar:
            cases=ar['starts'];pos=ar['centers']
        assert len(cases)==8 and pos.shape==(8,3,3,3)
        assert np.all(pos[:,0]==pos[0,0])
        assert np.all((pos[:,2,:,1]-base)*1000==Y[ii])
        assert np.max(abs(pos[:,1]-pos[:,2]))<.00005
        drift.append(float(1000*np.max(abs(pos[:,1]-pos[:,2]))))
        meta_rows=get(private/f'actions{i}.json')
        assert len(meta_rows)==48
        bycase=[]
        for mask,s in enumerate(cases):
            before,mid,after=pos[mask]
            assert np.max(abs((mid[:,1]-base)-(before[:,1]-base)*np.array([1-2*((mask>>k)&1)for k in range(3)])))<1e-10
            assert np.array_equal(mid[:,[0,2]],before[:,[0,2]])
            h=sig(s);hashes.append(h)
            with np.load(private/f'b{i}_{mask}.npz')as ar:
                byact=[]
                for a in range(6):
                    t=meta_rows[mask*6+a]
                    assert (i,mask,a,h)==(t['scene'],t['mask'],t['action'],t['state'])
                    tr=ar[str(a)];assert sig(tr)==t['trace']
                    ok,mv,ag,fo=stats(tr);byact.append(ok)
                    offsets.append(float(np.max(abs(tr[0,22:25]-after[a//2]))))
                    if t['limits']:limits.append([i,mask,a,t['limits']])
                bycase.append(byact)
        labels.append(bycase)
    return (np.asarray(labels,np.uint8),ids,hashes,limits,max(drift),max(displace),max(offsets))
def summary(E,Y):
    ii,mm,kk=np.indices(Y.shape)
    right=kk*2+(Y>0)
    good=E[ii,mm,right,kk]
    bad=E[ii,mm,right^1,kk]
    wrong=int(E.sum()-good.sum()-bad.sum())
    return dict(n_scenes=len(E),branches=len(E)*48,total_each_direction=int(good.size),
       toward=int(good.sum()),away=int(bad.sum()),unintended=wrong,by_mask=good.sum((0,2)).tolist(),
       by_slot=good.sum((0,1)).tolist(),min_absolute_mm=round(float(np.min(abs(Y))),5),
       max_absolute_mm=round(float(np.max(abs(Y))),5),history_failures=len(E)*3)
def main(jobs,export):
    assert __debug__
    check(Path('bank.lock'));Y=sensors(public())
    for line in Path('source.sha256').read_text().splitlines():
        h,p=line.split('  ',1);assert sha(Path(p))==h
    E=np.zeros((256,8,6,3),np.uint8);all_ids=[];all_hashes=[];clipped=[]
    d0=h0=off=0.
    with ProcessPoolExecutor(max_workers=jobs)as pool:
        for j,(y,ids,hashes,limits,drift,displ,ofs) in enumerate(pool.map(one,range(24))):
            E[j::24]=y;all_ids.extend(ids);all_hashes.extend(hashes);clipped.extend(limits)
            d0=max(d0,drift);h0=max(h0,displ);off=max(off,ofs)
    assert len(set(all_ids))==256 and len(set(all_hashes))==2048
    assert off<.00005
    out=Path('endpoints.npy');rep=Path('physics.json')
    if export and not out.exists():
        t=Path('endpoints.tmp.npy');np.save(t,E);t.rename(out)
    assert np.array_equal(E,np.load(out))
    desc=dict(dev=summary(E[:64],Y[:64]),test=summary(E[64:],Y[64:]),all=summary(E,Y),limit_events=clipped,
       max_miss_motion_mm=round(h0,8),max_equilibration_drift_mm=round(d0,8),max_start_shift_mm=round(off*1e3,8),
       endpoints=sha(out),seal=sha(Path('bank.lock')),sensors=sha(Path('sensors.npy')),public=sha(Path('public.jsonl')))
    if export and not rep.exists():rep.write_text(json.dumps(desc,indent=2)+'\n')
    assert get(rep)==desc
    print('physics verification passed',desc['test'],desc['endpoints'])
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=4);p.add_argument('--export',action='store_true')
    a=p.parse_args();main(a.jobs,a.export)
