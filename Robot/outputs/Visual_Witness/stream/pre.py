from pathlib import Path
import numpy as np, json,hashlib
import sys
sys.path.extend(['run','certificate','stream'])
from seal import encode,sha
from perception import features,decode_rgb
R=Path('stream')
def memory():
    a=[json.loads(l)for l in (R/'phys/public.jsonl').read_text().splitlines()]
    assert [v['scene'] for v in a]==list(range(256))
    return b''.join(encode(v['history']) for v in a)
def cache():
    m=dict(np.load('results/vision.npz'))
    a=np.full((256,8,5,2,2),9,np.int8);h=hashlib.sha256()
    for i in range(256):
        for k in range(8):
            for v in range(5):
                for d in ([0] if v<3 else [1,2]):
                    x=(R/'rgb'/('%03d'%i)/('%d_%d_%d.jpg'%(k,v,d))).read_bytes()
                    y,gap=decode_rgb(x,v,m)
                    h.update(x)
                    if v<3:a[i,k,v,:,0]=y[0]
                    else:a[i,k,v,d-1,:]=y
    return a,h.hexdigest()
if __name__=='__main__':
    a=memory();mem=R/'results/memory.bin';p=R/'results/images.npz'
    if '--verify'not in sys.argv:mem.write_bytes(a)
    else:assert mem.read_bytes()==a
    print(sha(mem),flush=True)
    z,h=cache();print(h,flush=True)
    if '--verify'not in sys.argv:np.savez_compressed(p,x=z,sha=h)
    else:
        d=np.load(p);assert np.array_equal(d['x'],z)and str(d['sha'])==h
