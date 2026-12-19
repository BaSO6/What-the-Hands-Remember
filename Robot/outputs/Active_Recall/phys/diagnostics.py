"""Post-unseal physical-only control for spillovers and near misses."""
from pathlib import Path
import json,sys,os,csv,io
import numpy as np
from combine import parts
from verify import stats
def assess():
    E=np.load('endpoints.npy');Y=np.load('sensors.npy')
    ii,mm,kk=np.indices(Y.shape);act=2*kk+(Y>0)
    correct=E[ii,mm,act,kk]
    def spill(x):
        tests=[]
        for k in range(3):
            for b in (0,1):
                ids=[m for m in range(8) if (m>>k)&1==b]
                p=x[:,ids,k]
                tests.extend(np.ptp(p,axis=1).tolist())
        return dict(strata=len(tests),varied=sum(tests))
    failures=[];causes={}
    for i,m,k in np.argwhere(correct==0):
        a=act[i,m,k]
        with np.load(parts()[i%24]/'private'/f'b{i}_{m}.npz')as f:tr=f[str(a)]
        ok,moves,angles,forces=stats(tr);assert ok[k]==0
        end=(tr[-300:,k*3+2]-tr[0,k*3+2])*1e3
        bilateral=forces[-300:,k].min()
        tilt=angles[-300:,k].max()
        others=[q for q in range(3)if q!=k]
        issues=dict(lift=end.min()<60,range=np.ptp(end)>3,force=bilateral<.2,tilt=tilt>=15,other_motion=moves[others].max()>2,other_tilt=angles[:,others].max()>=2,other_force=forces[:,others].max()>=.2)
        bad='+'.join(name for name,v in issues.items()if v)
        assert bad
        group='dev'if i<64 else 'test'
        ct=causes.setdefault(group,{})
        ct[bad]=ct.get(bad,0)+1
        failures.append(dict(scene=int(i),mask=int(m),slot=int(k),action=int(a),split=group,failed=bad,min_lift_mm=round(float(end.min()),4),max_tilt_deg=round(float(tilt),4),min_force_N=round(float(bilateral),5)))
    return dict(dev=spill(correct[:64]),test=spill(correct[64:]),causes=causes),failures
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    out,rows=assess()
    p=Path('diagnostics.json');f=Path('strict_failures.csv');s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--export'in sys.argv:
        if not p.exists():p.write_text(json.dumps(out,indent=2)+'\n')
        if not f.exists():f.write_text(s.getvalue())
    assert json.loads(p.read_text())==out and f.read_text()==s.getvalue()
    print(out)
