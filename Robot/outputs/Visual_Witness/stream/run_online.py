"""Pre-test lock and deployment. Exactly one masked world per round, acquired RGB only."""
from pre import *
from environment import experiment,FAMILIES
from active import *
from multiprocessing import Pool
import hashlib,time
mem=(R/'results/memory.bin').read_bytes()
a=np.load(R/'results/images.npz')['x']
import os
T={m:json.loads(Path('results',m,'frozen.json').read_text()) for m in ['gemma','qwen']}
PL={m:Planner(T[m]['table'])for m in T}
def simulate(x):
    m,j=x
    ix,t,q,k,d,p=experiment(j)
    store=np.zeros((len(ALGS),256,19),np.int32)
    for n,name in enumerate(ALGS):
        B=Belief()
        for y in range(256):
            def ask(v):return tuple(int(x)for x in a[ix[y],k[y],v,d[y]] if x!=9)
            h=mem[2*ix[y]:2*ix[y]+2]
            dest,tr,tree=test_one(name,PL[m],B,h,T[m]['fit'][q[y]],int(t[y]),ask)
            trace=sum((v+1)*7**l for l,(v,z) in enumerate(tr))
            store[n,y]=[dest,len(tr),trace,*tree]
    return store
if __name__=='__main__':
    files=[Path('decision.lock'),Path('results/vision.npz'),R/'PROTOCOL.md',R/'results/images.npz',R/'results/memory.bin',R/'phys/public.jsonl']
    files+=[R/x for x in ['pre.py','environment.py','active.py','planning.py','run_online.py','render.py','rgb.py']]
    files+=[Path('results',m,'frozen.json')for m in T]
    l={str(x):sha(x)for x in files}
    lock=R/'method.lock'
    if '--verify'in sys.argv:assert l==json.loads(lock.read_text())
    else:
        with lock.open('x') as f:json.dump(l,f,indent=1,sort_keys=True)
    print('locked',sha(lock),flush=True)
    start=time.time()
    for m in T:
        with Pool(int(os.getenv('WORKERS',12)))as pool:
            data=np.stack(pool.map(simulate,[(m,j)for j in range(96)],chunksize=2))
        out=R/'results'/(m+'.npz')
        if '--verify' in sys.argv:
            old=np.load(out)['data']
            assert np.array_equal(data,old),np.sum(data!=old)
        else:
            assert not out.exists()
            np.savez_compressed(out,data=data)
        print(m,sha(out),data.shape,round(time.time()-start,2),flush=True)
