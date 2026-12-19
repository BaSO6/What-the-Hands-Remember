"""Merge published histories and on-demand observations. Only integrity hashes are inspected for branches."""
from pathlib import Path
import numpy as np
import json,sys,hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text())
def check(p):
    for f,h in get(p).items():assert sha(Path(f))==h,f
def parts():return [Path(f'data/p{j:02d}')for j in range(24)]
def public():
    rows=[]
    for p in parts():check(p/'history.lock');rows.extend(get(p/'public.json'))
    rows.sort(key=lambda x:x['scene'])
    assert len(rows)==256 and len(set(r['physical_id']for r in rows))==256
    assert all(r['scene']==i and sorted(x['slot']for x in r['history'])==[0,1,2] and len(set(abs(x['signed_mm'])for x in r['history']))==len(set(x['distance_mm']for x in r['history']))==3 for i,r in enumerate(rows))
    stream=''.join(json.dumps(r)+'\n'for r in rows)
    data=Path('public.jsonl')
    if data.exists():assert data.read_text()==stream
    else:
        temp=data.with_suffix('.tmp');temp.write_text(stream);temp.rename(data)
    print('history',sha(data))
    return rows
def sensors(rows):
    Y=np.zeros((256,8,3),float)
    for j,p in enumerate(parts()):
        check(p/'worlds.lock')
        Y[j::24]=np.load(p/'sensors.npy')
    initial=np.array([[x['signed_mm']>0 for x in sorted(r['history'],key=lambda x:x['slot'])] for r in rows])
    flip=np.array([[(k>>i)&1 for i in range(3)]for k in range(8)],dtype=bool)
    assert np.equal(Y>0,initial[:,None,:]^flip[None,:,:]).all()
    assert np.abs(Y).min()>=37 and np.abs(Y).max()<43
    data=Path('sensors.npy')
    if data.exists():assert np.array_equal(np.load(data),Y)
    else:
        temp=Path('sensors.tmp.npy');np.save(temp,Y);temp.rename(data)
    print('sensors',sha(data),Y.shape)
    return Y
def seal():
    files=[Path(f)for f in ['public.jsonl','sensors.npy','source.sha256','combine.py']]+[p/x for p in parts()for x in ['history.lock','worlds.lock','branches.lock']]
    lock=Path('bank.lock')
    sig={str(k):sha(k)for k in files}
    if lock.exists():check(lock)
    else:lock.write_text(json.dumps(sig,indent=1))
    print('seal',sha(lock))
if __name__=='__main__':
    h=public()
    if 'sensors' in sys.argv or 'seal'in sys.argv:sensors(h)
    if 'seal'in sys.argv:seal()
