"""Seal a 3-slot archive before any request. No simulator or outcomes required."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

BYTES=27254
def digest(b):
    return hashlib.sha256(b).hexdigest()
def seal(folder):
    data=json.loads((folder/'rec.json').read_text())
    assert len(data)==3
    b=bytearray(b'RWCT\x01')
    for k,events in enumerate(data):
        assert len(events)==4
        actions=[r['action'] for r in events]
        assert sorted(actions) in [[0,j,j+5,j+10] for j in range(1,5)]
        b.extend(bytes([k,*actions]))
        samples=np.array([r['samples'] for r in events],dtype='<f2')
        assert samples.shape==(4,10,11) and np.isfinite(samples).all()
        b.extend(samples.tobytes())
        b.extend(bytes([0,3]))
        for trial in [0,3]:
            jpg=(folder/f'{k}_{trial}.jpg').read_bytes()
            assert 0<len(jpg)<=4096
            b.extend(struct.pack('<H',len(jpg)))
            b.extend(jpg)
            b.extend(bytes(4096-len(jpg)))
    assert len(b)==BYTES<=32768
    return bytes(b)

def unpack(b):
    assert len(b)==BYTES and b[:5]==b'RWCT\x01'
    pos=5
    for k in range(3):
        assert b[pos]==k
        actions=np.frombuffer(b,dtype='u1',count=4,offset=pos+1)
        pos+=5
        samples=np.frombuffer(b,dtype='<f2',count=440,offset=pos).reshape(4,10,11)
        assert np.all(np.isfinite(samples))
        pos+=880
        assert b[pos:pos+2]==bytes([0,3])
        pos+=2
        for _ in range(2):
            n=struct.unpack_from('<H',b,pos)[0]
            pos+=2
            assert 0<n<=4096 and b[pos:pos+2]==b'\xff\xd8' and not any(b[pos+n:pos+4096])
            pos+=4096
        yield actions,samples
    assert pos==len(b)

def export(src,dest,n,check=None):
    pub=Path(src)/'public'
    dest=Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    assert len(list(pub.glob('*/rec.json')))==n
    bins=dest.parent/(dest.stem+'_bins')
    bins.mkdir(exist_ok=True)
    rows=[];hashes=[]
    for i in range(n):
        b=seal(pub/f'{i:04}')
        if check:assert b==(Path(check)/f'{i:04}.bin').read_bytes()
        p=bins/f'{i:04}.bin'
        if p.exists():assert p.read_bytes()==b
        else:p.write_bytes(b)
        b=p.read_bytes()
        rows+=list(unpack(b))
        hashes.append(digest(b))
    actions,samples=map(np.stack,zip(*rows))
    # This public subset is sufficient to replay all telemetry-only readers.
    np.savez_compressed(dest,actions=actions,samples=samples,sha256=np.array(hashes,'S64'))
    print(dest,n,'archives sealed',BYTES,'bytes each',digest(dest.read_bytes()))

def read(path):
    with np.load(path,allow_pickle=False) as d:
        assert set(d.files)=={'actions','samples','sha256'}
        a=d['actions'].astype(int)
        x=d['samples'].astype(float)
    assert a.shape==(len(x),4) and x.shape==(len(a),4,10,11) and not len(a)%3
    return a,x

if __name__=='__main__':
    export(sys.argv[1],sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
