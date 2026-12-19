"""Controlled output paths on the exact same grid as collect.py."""
from collect import *
@torch.no_grad()
def controlled():
    b,tail=load()
    for i,name in enumerate(sorted(read(N/'support_lock.json'))):
        f=out/name
        if (f/'controlled.npz').is_file():continue
        while not (f/'tree.npz').is_file():time.sleep(2)
        tic=time.time()
        T,nodes,X,O,L,cap=bind(b,tail,name)
        with np.load(f/'packets.npz') as z: sha=z['sha']
        cond=[]
        for m in range(16):
            buf=(f/('%02d.bin'%m)).read_bytes()
            assert hashlib.sha256(buf).hexdigest()==sha[m]
            kv=restore(buf).view(b.shape).to('mps')
            op,Y=replay(tail,kv,X,cap,L[0])
            c=np.stack([gs.evaluate(T,nodes,Y.numpy(),mode)[0] for mode in 'FRC'])
            if m in [0,15]:
                old=TMP/name
                base=(np.load(old/'done.npz')['cond'][4,:3] if m==0 else np.load(old/'swap.npz')['cond'][0])
                np.testing.assert_allclose(c,base,atol=1e-14,rtol=1e-12)
            cond.append(c)
        np.savez_compressed(f/'controlled.npz',name=name,T=T,cond=cond,sha=sha)
        print(i,name,round(time.time()-tic,2),flush=True)
        torch.mps.empty_cache()
if __name__=='__main__': controlled()
