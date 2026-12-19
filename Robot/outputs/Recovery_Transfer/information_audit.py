"""Decision-loss accounting on equal-weight variants of the 31 historical cases.

This is a descriptive follow-up. The effective sample is 31 deliberately selected
subjects. It cannot be merged into either prespecified blind evaluation block.
All policies are trained on the same original 60 training scenes and then frozen.
"""
from pathlib import Path
from collections import defaultdict
import sys, json, csv, hashlib
import numpy as np
from memory import read,unpack,digest
from action_model import Reader,geometry,POS
import baseline as B

def ceiling(keys,Y,choices=None):
    cells=defaultdict(list)
    for i,k in enumerate(keys):cells[k].append(i)
    common=0
    for members in cells.values():
        common+=int(Y[members].sum(0).max())
        if choices is not None:
            assert len(set(choices[members]))==1,'policy changed at fixed memory'
    oracle=int(Y.any(1).sum())
    result=dict(cells=len(cells),within_cell_oracle=common,unavoidable=oracle-common)
    if choices is not None:
        wins=int(Y[np.arange(len(Y)),choices].sum())
        assert wins<=common<=oracle<=len(Y)
        result.update(wins=wins,unrecovered_within_cell=common-wins)
    return result

def tests():
    Y=np.array([[1,0,0],[0,1,0],[1,1,0],[0,0,0]])
    assert ceiling([0]*4,Y)==dict(cells=1,within_cell_oracle=2,unavoidable=1)
    assert ceiling([0,1,0,1],Y)['unavoidable']==0
    Y=np.array([[1,1,0],[1,0,1],[0,1,1]])
    assert all(Y[i]@Y[j] for i in range(3) for j in range(3))
    assert ceiling([0]*3,Y)['unavoidable']==1

def solve(root):
    root=Path(root)
    d=json.loads((root/'worlds.json').read_text())
    assert len(d)==310
    ids=sorted(d)
    labels=np.array([d[v]['outcomes'] for v in ids],int)
    slots=np.array([d[v]['slot'] for v in ids])
    prefix=[(d[v]['scene'],d[v]['slot']) for v in ids]
    full=[];pub=[];compact=[];observed=[];data=[]
    with np.load(root/'archives.npz') as z:
        for v,k,case in zip(ids,slots,prefix):
            sha=d[v]['sha'];b=z[sha].tobytes()
            assert digest(b)==sha
            r=list(unpack(b));data.extend(r)
            compact.append((*case,b''.join(a.tobytes()+x.tobytes() for a,x in r)))
            full.append((*case,b))
            pub.append((*case,d[v]['public_sha']))
            observed.append(r[k][0])
    h=tuple(np.stack(w) for w in zip(*data))
    h=(h[0].astype(int),h[1].astype(float))
    t=read('data/dev.npz')
    train=np.load('data/dev_y.npz')['y'].astype(float)
    ix=3*np.arange(len(labels))+slots
    M=Reader().fit(t,train)
    q,(f,_,_)=M.scores(h)
    b=B.fit(B.features(t),train);b.n_jobs=1
    old=B.predict(B.features(h),b).argmax(1)
    choice=dict(primary=f.argmax(1)[ix],original=old[ix],flat160=q.argmax(1)[ix],
       nearest=10+np.abs(geometry(h)[-1][ix,None]+10-POS).argmin(1))
    frozen=np.load('predictions_dev/legacy.npz')
    tag={'primary':'W1I1A1','original':'original','flat160':'flat160','nearest':'nearest'}
    for j,v in enumerate(ids):
        if d[v]['world']=='original':
            for name,p in choice.items():
                assert int(p[j])==frozen[tag[name]][d[v]['scene']*3+d[v]['slot']]
    cells={k:ceiling(keys,labels) for k,keys in [
        ('prior_case_only',prefix),('decoded_fp16',compact),('sealed_archive',full),('recorded_public',pub)]}
    assert cells['sealed_archive']['unavoidable']==json.loads((root/'summary.json').read_text())['unavoidable_misses_in_grid']
    assert cells['prior_case_only']['unavoidable']>=cells['decoded_fp16']['unavoidable']>=cells['sealed_archive']['unavoidable']>=cells['recorded_public']['unavoidable']
    study=dict(n=len(labels),no_skill=int((~labels.any(1)).sum()),solvable=int(labels.any(1).sum()),
               history_all_failed=int((~np.take_along_axis(labels,np.array(observed).astype(int),axis=1).any(1)).sum()),
               memory=cells,policies={name:ceiling(compact,labels,v) for name,v in choice.items()})
    for v in study['policies'].values():
        assert study['no_skill']+v['unavoidable']+v['unrecovered_within_cell']+v['wins']==study['n']
    (root/'information.json').write_text(json.dumps(study,indent=2,sort_keys=True)+'\n')
    with open(root/'decisions.csv','w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['id','scene','slot','sha','mass_kg','mu','successful',*choice])
        for i,v in enumerate(ids):
            row=d[v];w.writerow([v,row['scene'],row['slot'],row['sha'],row['mass'],row['mu'],
               ' '.join(map(str,np.flatnonzero(labels[i]))),*[values[i] for values in choice.values()]])
    print(json.dumps(study,indent=2))
if __name__=='__main__':
    tests()
    if len(sys.argv)>1:solve(sys.argv[1])
