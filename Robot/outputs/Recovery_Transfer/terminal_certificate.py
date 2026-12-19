"""Independently check terminal labels with the two previously unlogged scalar tests.

Original metrics include five necessary conditions. For every branch satisfying
all five, regenerate the exact original trajectory and require equality of the
original SHA-256 and final state. Only the missing last-300ms height range and
maximum neighbour inclination are added. No resampling and no relabelling.
"""
import sys,json,argparse,concurrent.futures,os
from pathlib import Path
import numpy as np
from memory import digest

def read_table(tag):
    with np.load('branches/'+tag+'.npz') as b:
        y=b['labels'].astype(bool);values=b['metrics'];hashes=b['hashes']
        assert b['columns'].tolist()==['lift','tilt','force','motion','to_others','other_force','max_force']
        h,a,c,m,o,f,g=np.moveaxis(values,-1,0)
        check=(h>=60)&(a<15)&(c>=.2)&(o<=2)&(f<.2)
        assert not np.any(y&~check)
    with np.load(f'data/{tag}_y.npz') as t:
        assert np.array_equal(t['y'],y)
        assert digest(hashes.tobytes().hex().encode())==str(t['trace_digest'])
    return y,values,hashes,check

def replay(tag,tasklist,raw,folder):
    import physics as P
    m,assets=P.build();q=P.homepose(m);idx=P.setup(m)
    P.BASE_MASS=m.body_mass[idx[0]].copy();P.BASE_INERTIA=m.body_inertia[idx[0]].copy()
    cid=m.camera('front').id;m.cam_pos[cid]=[.98,0,.45];m.cam_fovy[cid]=43
    with np.load('references.npz') as arrays:
        refs={(k,a):arrays[f'{k}_{a}_0'] for k in range(3) for a in range(15)}
    y,values,hashes,expected=read_table(tag)
    with np.load(f'data/{tag}_y.npz') as t:
        seed=int(t['seed'])
        cp=t['checkpoint'];assert assets==json.loads(str(t['assets']))
    for i in tasklist:
        name=folder/f'{i:04}.json'
        if name.exists():continue
        scene=json.loads((raw/'private'/f'{i:04}.json').read_text())
        assert scene['i']==i and scene['seed']==seed
        s,phys,plan=P.setup_scene(m,q,seed,i)
        assert digest(s.tobytes())==cp[i].decode()==scene['checkpoint'] and phys==scene['phys']
        rows=[]
        for k,a in np.argwhere(expected[i*3:i*3+3]):
            j=i*3+k
            tr,end,_,_=P.run(m,idx,s,refs[k,a],k)
            assert digest(tr.tobytes())==hashes[j,a,0].tobytes().hex()
            assert digest(end.tobytes())==hashes[j,a,1].tobytes().hex()
            height=1.e3*(tr[-300:,3*k+2]-tr[0,3*k+2])
            tilt=np.rad2deg(np.arccos(np.clip(tr[:,9:12],-1,1)))
            others=[l for l in range(3) if l!=k]
            zrange=float(height.max()-height.min())
            side=float(tilt[:,others].max())
            assert height.min()==values[j,a,0]
            assert tilt[-300:,k].max()==values[j,a,1]
            assert (zrange<=3. and side<2.)==bool(y[j,a])
            rows.append([int(j),int(a),zrange,side])
        tmp=name.with_suffix('.tmp');tmp.write_text(json.dumps(rows));os.replace(tmp,name)
        print(tag,i,len(rows),flush=True)

def collect(folder,out,tag):
    y,v,h,m=read_table(tag)
    entries=[]
    for i in np.flatnonzero(m.reshape(-1,45).any(1)):
        entries+=json.loads((folder/f'{i:04}.json').read_text())
    j,a,zrange,side=np.asarray(entries).T
    assert np.array_equal(np.column_stack([j,a]),np.argwhere(m))
    f=out/(tag+'_terminal.npz')
    np.savez_compressed(f,index=np.column_stack([j,a]).astype('<u4'),height_range_mm=zrange,
        neighbor_max_deg=side,trace_digest=np.array(digest(h.tobytes().hex().encode())))
    return verify(out,tag)

def verify(out,tag):
    y,v,h,ok=read_table(tag)
    with np.load(out/(tag+'_terminal.npz')) as z:
        assert np.array_equal(np.argwhere(ok),z['index'])
        assert z['trace_digest']==digest(h.tobytes().hex().encode())
        height=z['height_range_mm'];angle=z['neighbor_max_deg']
        assert np.isfinite(height).all() and np.isfinite(angle).all()
        assert (height>=0).all() and (angle>=0).all()
        result=ok.copy()
        result[ok]=(height<=3)&(angle<2)
        assert np.array_equal(y,result)
        exceptions=[dict(scene=int(i//3),slot=int(i%3),action=int(a),height_range_mm=float(dz),
                    neighbor_max_deg=float(deg)) for (i,a),dz,deg in zip(z['index'],height,angle)
                    if dz>3 or deg>=2]
    return dict(tag=tag,all_labels=int(y.size),physical_replays=int(ok.sum()),successes=int(y.sum()),
                excluded_by_existing_metrics=int((~ok).sum()),excluded_by_new_metrics=exceptions,
                mismatches=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--output',type=Path,default=Path('branches'))
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('logs/terminal'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--exceptions-only',action='store_true')
    args=parser.parse_args();tag=args.tag
    if args.raw:
        cache=args.cache/tag;cache.mkdir(exist_ok=True,parents=True)
        y,_,_,m=read_table(tag)
        eligible=m&~y if args.exceptions_only else m
        ids=np.flatnonzero(eligible.reshape(-1,45).any(1)).tolist()
        w=args.workers
        if w==1:replay(tag,ids,args.raw,cache)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=w) as pool:
                jobs=[pool.submit(replay,tag,ids[i::w],args.raw,cache) for i in range(w)]
                for job in jobs:job.result()
        if args.exceptions_only:
            for i in ids:
                for j,a,dz,angle in json.loads((cache/f'{i:04}.json').read_text()):
                    if not y[j,a]:print(j//3,j%3,a,dz,angle)
            sys.exit(0)
        info=collect(cache,args.output,tag)
    else:info=verify(args.output,tag)
    print(json.dumps(info))
    if args.raw:(args.output/(tag+'_terminal.json')).write_text(json.dumps(info,indent=2)+'\n')
