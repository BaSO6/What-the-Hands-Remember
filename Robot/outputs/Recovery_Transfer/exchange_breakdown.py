"""Check if the conflict-pair gain comes from recalling a prior success."""
from pathlib import Path
from collections import Counter
import json,csv,sys
import numpy as np
def main(root):
    d=json.loads(Path('twins/results/worlds.json').read_text())
    rr=list(csv.DictReader((root/'exchanges.csv').open()))
    status={k:bool(any(v['outcomes'][a] for a in v['actions'])) for k,v in d.items()}
    out={}
    for reader in ['primary','flat160']:
        a=out[reader]={}
        for mode in ('two_fail','prior'):
            s=[r for r in rr if r['reader']==reader and r['disjoint']=='1'
               and (status[r['a']] or status[r['b']])==(mode=='prior')]
            data=np.array([list(map(int,r['successes_per_mask'].split())) for r in s])
            v=dict(pairs=len(s),real_both=int((data[:,7]==2).sum()),real=int(data[:,7].sum()),
                   swapped=int(data[:,0].sum()),targets=sorted(set(r['scene']+'_'+r['slot'] for r in s)))
            v['attribution']={k:round(sum(float(r[k]) for r in s),3) for k in
                              ('finger_force','aperture','image_track')}
            a[mode]=v
    assert out['primary']['two_fail']['pairs']+out['primary']['prior']['pairs']==57
    (root/'prior_check.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out)
if __name__=='__main__':main(Path(sys.argv[1]))
