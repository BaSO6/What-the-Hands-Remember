"""Aggregate all 256 scenes in this new stream. Never slice off the first 64."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from verify import summary
def check():
    p=Path("physics.json")
    info=json.loads(p.read_text())
    for k,file in [('public','public.jsonl'),('sensors','sensors.npy'),('endpoints','endpoints.npy'),('seal','bank.lock')]:
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==info[k]
    E=np.load('endpoints.npy');Y=np.load('sensors.npy')
    assert E.shape==(256,8,6,3) and Y.shape==(256,8,3)
    assert summary(E,Y)==info['all']
    i,j,k=np.indices(Y.shape)
    correct=E[i,j,2*k+(Y>0),k]
    groups=np.stack([correct[:,[m for m in range(8)if m>>c&1==b],c]for c in range(3)for b in range(2)],1)
    assert groups.shape==(256,6,4)
    out=dict(validation=info['all'],strata=groups.shape[0]*groups.shape[1],varied=int((groups.min(2)!=groups.max(2)).sum()),failed_in_all_four=int((groups.max(2)==0).sum()))
    p=Path('stream_physics.json')
    if '--export' in sys.argv:
        with p.open('x') as f:json.dump(out,f,indent=2)
    assert json.loads(p.read_text())==out
    print(out)
if __name__=='__main__':check()
