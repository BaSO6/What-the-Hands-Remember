"""Scoring side only. For new test splits invoke *after* sealing predictions."""
import sys,json
from pathlib import Path
import numpy as np
from memory import digest

def export(src,dest,n,seed):
    src=Path(src)/'private'
    dest=Path(dest)
    y=[];slip=[];checks=[];traces=[];assets=None
    assert len(list(src.glob('*.json')))==n
    for i in range(n):
        d=json.loads((src/f'{i:04}.json').read_text())
        assert d['i']==i and d['seed']==seed
        assert digest(np.load(src/f'{i:04}.npy').tobytes())==d['checkpoint']
        checks.append(d['checkpoint'])
        if assets is None:assets=d['assets']
        assert assets==d['assets']
        assert len(d['details'])==45 and len(d['past'])==12
        assert sorted((m['k'],m['a']) for m in d['details'])==[(k,a) for k in range(3) for a in range(15)]
        for m in d['details']:
            assert d['outcomes'][m['k']][m['a']]==m['success']
            traces.append(m['trace']+m['end'])
        y.extend(d['outcomes'])
        for k in range(3):
            hist=[h for h in d['past'] if h['k']==k]
            assert len(hist)==4
            slip.append(sum(int(h['slip']) for h in hist))
    assert len(set(checks))==n
    y=np.array(y,dtype=np.uint8)
    assert y.shape==(n*3,15) and np.isin(y,[0,1]).all()
    np.savez_compressed(dest,y=y,slips=np.array(slip,'u1'),seed=np.array(seed),checkpoint=np.array(checks,'S64'),
                        trace_digest=np.array(digest(''.join(traces).encode())),assets=np.array(json.dumps(assets,sort_keys=True)))
    print(dest,n,'scenes',45*n,'branches',digest(dest.read_bytes()))
if __name__=='__main__':
    export(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
