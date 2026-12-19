"""Offline bank of possible historical trials, old simulation fixtures only.

Rerender the 13 possible probe actions for each slot. Only 4 per slot are ever
placed into a policy's sealed memory. All selections depend solely on exposure
zero. The bank is kept separate from action selection.
"""
import argparse,sys,json,tempfile,os,concurrent.futures
from pathlib import Path
import numpy as np
from memory import digest,seal,unpack

CODES=np.array([0,1,2,3,4,6,7,8,9,11,12,13,14])

def scenarios():
    d=json.loads(Path('twins/results/worlds.json').read_text())
    trials=[(f'old_{i:04}',i,-1,None) for i in range(96)]
    trials.extend((name,r['scene'],r['slot'],(r['mass'],r['mu'])) for name,r in sorted(d.items()) if r['world']!='original')
    assert len(trials)==375
    return trials

def rebuild(a,table,jpg):
    # The same record layout as memory.seal, independently tested on every original archive.
    import struct
    b=bytearray(b'RWCT\x01')
    for k in range(3):
        entry=a[k]
        b.extend(bytes([k,*entry]))
        b.extend(table[k,entry].astype('<f2').tobytes())
        b.extend(bytes([0,3]))
        for i in (0,3):
            item=jpg[k,entry[i]]
            assert 0<len(item)<=4096
            b.extend(struct.pack('<H',len(item)));b.extend(item);b.extend(bytes(4096-len(item)))
    assert len(b)==27254
    return bytes(b)

def worker(w,n,raw,legacy,archive):
    import material_twins as P
    P.assert_generator()
    m,assets=P.build();q=P.homepose(m);idx=P.setup(m)
    P.BASE_MASS=m.body_mass[idx[0]].copy();P.BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id;m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    with np.load('references.npz') as arrays:
        refs={(k,a):arrays[f'{k}_{a}_0'] for k in range(3) for a in CODES}
    cam=P.mj.Renderer(m,height=192,width=320)
    try:
        for name,i,target,values in scenarios()[w::n]:
            p=raw/(name+'.npz')
            if p.exists():continue
            base=json.loads((legacy/'confirm/private'/f'{i:04}.json').read_text())
            assert assets==base['assets'] and base['seed']==62190819
            s,phys,plan=P.setup_material(m,q,62190819,i,target,values)
            if values is None:
                assert digest(s.tobytes())==base['checkpoint']
                old=(legacy/'archives/shared_uniform'/f'{i:04}.bin').read_bytes()
            else:
                older=json.loads((archive/(name+'.json')).read_text())
                assert digest(s.tobytes())==older['checkpoint']
                old=(archive/(name+'.bin')).read_bytes()
            seen=list(unpack(old))
            original=np.stack([z[0] for z in seen]).astype(int)
            samples=np.zeros((3,15,10,11),'<f2')
            images={};traces=np.zeros((3,15,2,32),'u1')
            for k in range(3):
                assert original[k].tolist()==[a for j,a in plan if k==j]
                for a in CODES:
                    tr,end,obs,frames=P.run(m,idx,s,refs[k,a],k,cam)
                    sh=[digest(tr.tobytes()),digest(end.tobytes())]
                    if target<0 or k==target:
                        check=base['details'][k*15+a] if target<0 else older['branches'][a]
                        assert sh==[check['trace'],check['end']]
                        assert P.metrics(tr)[k]['success']==check['success']
                    traces[k,a]=np.frombuffer(bytes.fromhex(''.join(sh)),'u1').reshape(2,32)
                    samples[k,a]=obs
                    images[k,a]=P.packet(frames)
                assert np.array_equal(samples[k,original[k]],seen[k][1])
                assert np.all(samples[k,CODES,0,8:]==samples[k,0,0,8:])
            assert rebuild(original,samples,images)==old
            vals=[images[k,a] for k in range(3) for a in CODES]
            lengths=np.array(list(map(len,vals)),dtype='<u2')
            data=np.frombuffer(b''.join(vals),'u1')
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,samples=samples[:,CODES],original=original,trace_hash=traces[:,CODES],
                image_data=data,image_lengths=lengths,previous=np.array(digest(old)),checkpoint=np.array(digest(s.tobytes())))
            os.replace(tmp,p)
            print(name,'verified',flush=True)
    finally:
        if hasattr(cam,'close'):cam.close()

def extract(raw,name):
    rows=np.load(raw/(name+'.npz'))
    lengths=rows['image_lengths']
    b=rows['image_data'].tobytes()
    assert lengths.sum()==len(b)
    cursor=0;jpg={}
    for ix,length in enumerate(lengths):
        v=b[cursor:cursor+length];cursor+=length
        jpg[ix//len(CODES),CODES[ix%len(CODES)]]=v
    table=np.zeros((3,15,10,11),'<f2')
    table[:,CODES]=rows['samples']
    assert digest(rebuild(rows['original'],table,jpg))==str(rows['previous'])
    return rows,table,jpg

if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--workers',type=int,default=3)
    c.add_argument('--legacy',type=Path,default=Path('old'))
    c.add_argument('--twins',type=Path,default=Path('twins/raw'))
    c.add_argument('--raw',type=Path,default=Path('writer/raw'))
    args=c.parse_args()
    args.raw.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(worker,j,args.workers,args.raw,args.legacy,args.twins) for j in range(args.workers)]
        for f in jobs:f.result()
    assert len(list(args.raw.glob('*.npz')))==375
