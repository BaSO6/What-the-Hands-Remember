from pathlib import Path
import numpy as np, torch
import measures as M
import hashlib,time
D=Path(__file__).resolve().parent
W=Path('work')
torch.set_num_threads(1)
def audit():
    rows=[]
    for stage,n in [('dev',26),('fresh',18)]:
        names=sorted(f.stem for f in (D/stage/'design').glob('*.json'))
        assert len(names)==n
        for w in names:
            stamp=D/'results/precision'/stage/(w+'.csv')
            while not stamp.exists():time.sleep(1)
            base=W/('g7/beam' if stage=='dev' else 'g8/panel')
            nodes=torch.load(base/(w+'_L31.pt'),weights_only=True,map_location='cpu')['nodes']
            a,b=np.load(D/stage/'fp32'/(w+'.npz')),np.load(D/stage/'round'/(w+'.npz'))
            T=[tuple(t) for t in a['T'].tolist()]
            keep={t[:i] for t in T for i in range(7)}
            ids={t:i for i,t in enumerate(t for t in nodes if t in keep)}
            assert len(ids)==len(keep)
            for r in M.read(stamp):
                k=r['method']
                f=W/'g9/precision'/stage/w/(k+'.pt')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha']
                L=torch.load(f,weights_only=True,map_location='cpu')
                assert list(L.shape)==[len(keep),32064] and L.dtype==torch.float32
                entry=dict(stage=stage,world=w,method=k,nodes=len(keep))
                for name,z,values in [('fp32',a,L),('round',b,L.bfloat16())]:
                    pr=values.double().softmax(-1).numpy()
                    cond=[]
                    for t in T:
                        g=pr[ids[t[:6]]]
                        cond.append([pr[ids[t[:i]],t[i]] for i in range(6)]+[g[31809:].sum() if t[6]>=31809 else g[:31809].sum()])
                    e=np.max(abs(np.array(cond)/z[k+'_cond']-1))
                    assert e<1.e-10
                    greedy=()
                    while greedy in ids:greedy+=(int(pr[ids[greedy]].argmax()),)
                    assert tuple(z[k+'_greedy'])==greedy
                    entry[name]=e
                rows.append(entry)
        print(stage,len(rows),max(r['fp32'] for r in rows))
        M.save(D/'results/precision_audit.csv',rows)
if __name__=='__main__':audit()
