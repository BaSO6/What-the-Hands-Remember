"""Offline census for equal-information replay. Run only from the original Robot checkout."""
import sys
sys.path.insert(0,'outputs/Probability_Study/code')
from allocate import *
from menu import generate
out=Path('work/revision4/runs')
@torch.no_grad()
def main():
    b,tail=load()
    for i,name in enumerate(sorted(read(N/'support_lock.json'))):
        f=out/name
        f.mkdir(exist_ok=True)
        if (f/'tree.npz').is_file():continue
        tic=time.time()
        T,nodes,X,O,L,cap=bind(b,tail,name)
        P=b.prompt.cpu().view(64,-1,128)
        old=TMP/name
        maps=generate(np.load(old/'before.npz')['policies'][3],np.load(old/'plans.npz')['policies'][0],i)
        header=(old/'kl.bin').read_bytes()
        center,(items,_)=prepare_center(P)
        digests=[]
        for m,locus in enumerate(maps):
            buf=serialize(header,locus,P,items)
            assert len(buf)==16384+4096*P.shape[1]
            if m in [0,15]:assert buf==(old/('kl.bin' if m==0 else 'swapKL.bin')).read_bytes()
            digests.append(hashlib.sha256(buf).hexdigest())
            (f/('%02d.bin'%m)).write_bytes(buf)
        np.savez_compressed(f/'packets.npz',maps=maps.astype('uint8'),sha=digests)
        cond=[];gre=[]
        for m in range(16):
            buf=(f/('%02d.bin'%m)).read_bytes()
            kv=restore(buf).view(b.shape).to('mps')
            op,Y=replay(tail,kv,X,cap,L[0])
            B=native(b,X,op,L[0])
            c,u=gs.evaluate(T,nodes,B.numpy(),'N')
            if m in [0,15]:
                base=(np.load(old/'done.npz')['cond'][4,3] if m==0 else np.load(old/'native.npz')['cond'][0])
                np.testing.assert_allclose(c,base,atol=1e-14,rtol=1e-12)
            cond.append(c);gre.append(list(u)+[-1]*(7-len(u)))
        np.savez_compressed(f/'tree.npz',name=name,T=T,cond=cond,greedy=gre)
        print(i,name,round(time.time()-tic,2),flush=True)
        torch.mps.empty_cache()
if __name__=='__main__':main()
