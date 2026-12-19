"""Offline mirror audit. Export only after all decisions are sealed."""
from pathlib import Path
import csv,sys,json,os,io
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from verify import stats,sig
from combine import sha,rows
def main(export=False):
    os.chdir(D);assert __debug__
    for f in ('lock.sha256','sealed.sha256'):
        for line in Path(f).read_text().splitlines():
            h,p=line.split('  ',1)
            assert sha(Path(p))==h
    sample=rows(Path('../public.jsonl'))[:24]
    tab=[];complete=set();max_drift=0;moved=set();max_residual=0
    counts=[0,0];totals=[0,0];unintended=0
    for b in range(4):
        base=Path(f'part{b}')
        for k,v in json.loads((base/'seal.json').read_text()).items():assert sha(Path(k))==v
        states=np.load(base/'private/checkpoints.npy')
        xyz=np.load(base/'private/centers.npy')
        assert states.shape[0]==6 and xyz.shape==(6,3,3,3)
        for r in rows(base/'private/outcomes.jsonl'):
            i=r['scene'];a=r['action'];k=r['slot']
            assert i%4==b and 0<=i<24 and 0<=a<6 and a//2==k and a%2==r['direction']
            assert (i,a)not in complete;complete.add((i,a))
            assert r['physical_id']==sample[i]['physical_id'] and r['shifted_id']==sig(states[i//4])
            moved.add(r['shifted_id'])
            before,now,after=xyz[i//4]
            y=np.array([-.18,0.,.18])
            assert np.allclose(before[:,1]+now[:,1],2*y,rtol=0,atol=1e-12)
            assert np.allclose(before[:,[0,2]],now[:,[0,2]],rtol=0,atol=1e-12)
            max_drift=max(max_drift,float(abs(after-now).max())*1e3)
            max_residual=max(max_residual,float(abs(before[:,1]+after[:,1]-2*y).max())*1e3)
            assert max_drift<.05
            with np.load(base/f'private/traces{i}.npz')as z:tr=z[str(a)]
            assert sig(tr)==r['trace']
            ok,_,_,_=stats(tr)
            assert ok==[r['success'+str(t)] for t in range(3)]and ok[k]==r['success']
            assert np.allclose(tr[0,22:25],after[k],rtol=0,atol=1e-12)
            old=next(v['signed_mm']for v in sample[i]['history'] if v['slot']==k)
            assert old*(after[k,1]-y[k])<0
            agree=int(int(old>0)==a%2)
            counts[agree]+=ok[k];totals[agree]+=1;unintended+=sum(ok)-ok[k]
            tab.append({p:r[p]for p in ('scene','physical_id','action','slot','direction','success','success0','success1','success2','shifted_id')})
    assert totals==[72,72]and len(moved)==24 and len(complete)==144
    tab.sort(key=lambda x:(x['scene'],x['action']))
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(tab[0]),lineterminator='\n');w.writeheader();w.writerows(tab)
    def output(path,content):
        f=Path(path)
        if export and not f.exists():f.write_bytes(content.encode())
        assert f.read_bytes()==content.encode(),path
    output('endpoints.csv',buf.getvalue())
    summary=dict(scenes=24,branches=144,total_per_direction=72,history_direction=counts[1],
             mirrored_direction=counts[0],unintended_lifts=unintended,max_axis_drift_mm=max_drift,
             max_mirror_residual_after_settling_mm=max_residual,checksum=sha(Path('endpoints.csv')))
    output('physics.json',json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':main('--export'in sys.argv[1:])
