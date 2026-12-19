from tri import *
from importlib.metadata import version
def gen(split,block,workers,n,seed):
    base=Path(split)/('part%d'%block)
    base.mkdir(parents=True)
    priv=base/'private';priv.mkdir(mode=0o700)
    tm=time.monotonic()
    t0=time.time()
    m,hashes=build();indices=setup(m);q=homepose(m);r=refs(m,q)
    np.savez_compressed(priv/'references.npz',**r)
    def publish(f,rows):
        b=base/f;b.with_suffix('.tmp').write_text(''.join(json.dumps(x)+'\n'for x in rows));b.with_suffix('.tmp').replace(b)
    scenes={};public=[];answers=[];starts=[];prior=[];histories={}
    for i in range(block,n,workers):
        s,plan,dirs=start(m,q,seed,i);prior.append(s)
        hs=[];past=[];images=[]
        for k,h in plan:
            tr,u,s,pics=simulate(m,indices,s,r[f'h{k}_{h}'],k,images=(split=='dev' and i==0))
            stats=metrics(tr)
            assert max(x['motion']for x in stats)<.05 and max(x['max_force']for x in stats)==0
            assert tr[:,21].min()<.04 and tr[-1,21]>.075
            hs.append(features(tr,k))
            key=f'{i}_{k}';histories[key]=tr
            past.append(dict(k=k,h=h,trace=sh(tr.tobytes()),control=sh(u.tobytes()),end=sh(s.tobytes())))
            if pics:images+=pics[0:2]
        pid=sh(s.tobytes())
        scenes[i]=s,dirs,pid
        starts.append(s)
        public.append(dict(scene=i,physical_id=pid,history=hs))
        answers.append(dict(scene=i,physical_id=pid,dirs=dirs,stats=past))
        if images:np.save(priv/'history_pics.npy',images)
        print('wrote history',i,round(time.monotonic()-tm,1))
    np.save(priv/'before_history.npy',prior);np.save(priv/'checkpoints.npy',starts)
    np.savez_compressed(priv/'histories.npz',**histories)
    publish('private/history.jsonl',answers)
    publish('public.jsonl',public)
    rows=[]
    for i,(s,dirs,pid)in scenes.items():
        arrays={}
        for a in range(6):
            k=a//2
            tr,u,end,pics=simulate(m,indices,s,r[f'a{a}'],k,images=(i==0 and split=='dev'))
            stats=metrics(tr)
            assert sh(s.tobytes())==pid
            result=dict(scene=i,physical_id=pid,action=a,slot=k,direction=a%2,success=stats[k]['success'],
                   **{f'success{j}':stats[j]['success']for j in range(3)})
            limit=int(np.any((u<m.actuator_ctrlrange[:,0])|(u>m.actuator_ctrlrange[:,1]),axis=1).sum())
            arrays[str(a)]=tr
            rows.append(dict(result=result,trace=sh(tr.tobytes()),control=sh(u.tobytes()),end=sh(end.tobytes()),limit=limit))
            if pics:np.save(priv/f'action_{a}_pics.npy',pics)
        np.savez_compressed(priv/f'traces{i}.npz',**arrays)
        print('wrote six branches',i,round(time.monotonic()-tm,1))
    publish('private/results.jsonl',rows)
    meta=dict(seed=seed,n=n,worker=block,workers=workers,mag=MAG,ys=XS,scale=SCALE,
              launch=t0,finish=time.time(),versions={name:version(name)for name in ['mujoco','numpy','scipy','robosuite']},
              sources={fn:sh(Path(fn).read_bytes())for fn in ('tri.py','cpu.sh','run.py')},hashes=hashes)
    (priv/'meta.json').write_text(json.dumps(meta,indent=1))
    publish('sealed.jsonl',[dict(file=str(p.relative_to(base)),hash=sh(p.read_bytes()))for p in sorted(priv.iterdir())]+[dict(file='public.jsonl',hash=sh((base/'public.jsonl').read_bytes()))])
if __name__=='__main__':
    gen(sys.argv[1],*map(int,sys.argv[2:]))
