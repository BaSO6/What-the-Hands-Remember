"""Export and verify terminal physical metrics + per-branch hashes for portable replay.

This can only be used after the candidate choices have been committed. No
simulator state, physical material labels or generator metadata enter readers.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

FIELDS=('lift','tilt','force','motion','to_others','other_force','max_force')

def pack(raw,tag,output):
    y=np.load(f'data/{tag}_y.npz')
    n=len(y['checkpoint'])
    metrics=np.empty((n*3,15,len(FIELDS)),dtype='<f8')
    hashes=np.empty((n*3,15,2,32),np.uint8)
    labels=np.empty((n*3,15),dtype=np.uint8)
    for i in range(n):
        d=json.loads((raw/'private'/f'{i:04}.json').read_text())
        assert d['seed']==int(y['seed']) and d['i']==i
        assert d['checkpoint']==y['checkpoint'][i].decode()
        for j,u in enumerate(d['details']):
            k,a=divmod(j,15)
            assert (k,a)==(u['k'],u['a'])
            metrics[3*i+k,a]=[u[key] for key in FIELDS]
            hashes[3*i+k,a,0]=np.frombuffer(bytes.fromhex(u['trace']),dtype='u1')
            hashes[3*i+k,a,1]=np.frombuffer(bytes.fromhex(u['end']),dtype='u1')
            labels[3*i+k,a]=int(u['success'])
    output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output,metrics=metrics,columns=np.array(FIELDS),
                        hashes=hashes,labels=labels)

def verify(tag,output):
    y=np.load(f'data/{tag}_y.npz')
    with np.load(output,allow_pickle=False) as b:
        assert np.array_equal(b['labels'],y['y'])
        assert list(b['columns'])==list(FIELDS)
        assert hashlib.sha256(b['hashes'].tobytes().hex().encode()).hexdigest()==str(y['trace_digest'])
        assert np.isfinite(b['metrics']).all()
        lift,tilt,force,motion,other,of,mx=np.moveaxis(b['metrics'],-1,0)
        necessary=(lift>=60)&(tilt<15)&(force>=.2)&(other<=2)&(of<.2)
        # Height variation and nontarget tilt were applied during simulation.
        # Their values are not recoverable from the summary table alone.
        assert not (y['y'].astype(bool)&~necessary).any()
        return dict(targets=len(y['y']),branches=int(y['y'].size),successful_branches=int(y['y'].sum()),
                    digest_matches=True,all_successes_meet_recorded_conditions=True,
                    unclassified_by_necessary_conditions=int((~y['y'].astype(bool)&necessary).sum()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--raw',type=Path)
    p.add_argument('--dir',type=Path,default=Path('branches'))
    args=p.parse_args()
    out=args.dir/(args.tag+'.npz')
    if args.raw:pack(args.raw,args.tag,out)
    print(args.tag,verify(args.tag,out))
