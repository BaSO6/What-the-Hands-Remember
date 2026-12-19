"""Audit controlled decision floor and trace-level failure criteria after unlocking."""
import csv,json,io,os,sys,itertools
from pathlib import Path
import numpy as np
from combine import rows
def table(p):
    with Path(p).open()as f:return list(csv.DictReader(f))
def save(name,z):
    p=Path(name)
    fp=io.StringIO(newline='')
    w=csv.DictWriter(fp,fieldnames=list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
    if '--export' in sys.argv and not p.exists():p.write_text(fp.getvalue())
    assert p.read_text()==fp.getvalue()
os.chdir(Path(__file__).resolve().parent)
main=table('endpoints.csv');shifted=table('blindshift/endpoints.csv')
pub=rows(Path('public.jsonl'))
diag=[]
for r in main:
    i=int(r['scene']);a=int(r['action']);k=a//2
    if r['success']=='1' or int(next(x['signed_mm']for x in pub[i]['history']if x['slot']==k)>0)!=a%2:continue
    with np.load(f'formal/part{i%5}/private/traces{i}.npz')as data:t=data[str(a)]
    z=(t[-300:,3*k+2]-t[0,3*k+2])*1000
    peak=np.degrees(np.arccos(t[-300:,9+k].clip(-1,1))).max()
    force=t[-300:,12+2*k:14+2*k].min(axis=1)
    diag.append(dict(scene=i,action=a,slot=k,min_lift_mm=round(z.min(),4),span_mm=round(np.ptp(z),4),
        peak_tilt_deg=round(peak,4),min_contact_N=round(force.min(),4),insufficient_ms=int((force<.2).sum())))
save('strict_failures.csv',diag)
idx=[{(int(r['scene']),int(r['action'])):r for r in z} for z in (main,shifted)]
pairs=[]
for i,k in itertools.product(range(24),range(3)):
    groups=[{a for a in range(6)if int(x[i,a]['success'+str(k)])}for x in idx]
    for x in idx:assert all(x[i,a]['physical_id']==pub[i]['physical_id'] for a in range(6))
    pairs.append(dict(scene=i,target_slot=k,original='|'.join(map(str,sorted(groups[0]))),
       shifted='|'.join(map(str,sorted(groups[1]))),overlap=len(groups[0]&groups[1]),
       same_action_max=max(sum(int(a in g)for g in groups)for a in range(6)),
       independent_max=sum(int(bool(g))for g in groups)))
save('blindshift/comparison.csv',pairs)
print('Correct direction but failed',len(diag))
print('Same action max, independent max, total',sum(x['same_action_max']for x in pairs),sum(x['independent_max']for x in pairs),len(pairs)*2)
