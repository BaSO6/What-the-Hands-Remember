"""All within-subject material pairs, independently of exact archive equality."""
import json,csv,sys,itertools
from pathlib import Path
import numpy as np
from memory import read,unpack,digest
from action_model import inputs,geometry,Reader
from information_audit import ceiling

def examine(folder):
    table=list(csv.DictReader((folder/'decisions.csv').open()))
    subjects=[(int(r['scene']),int(r['slot'])) for r in table]
    array=np.load(folder/'archives.npz')
    trials=[]
    for row in table:
        b=array[row['sha']].tobytes();assert digest(b)==row['sha']
        trials.extend(unpack(b))
    ids=3*np.arange(310)+np.array([k for i,k in subjects])
    h=tuple(np.stack(v).astype(tp) for v,tp in zip(zip(*trials),(int,float)))
    full,edge=inputs(h,True)
    reduced,_=inputs(h,False)
    t=read('data/dev.npz')
    model=Reader().fit(t,np.load('data/dev_y.npz')['y'].astype(float))
    score=model.scores(h)[1][0][ids]
    assert np.array_equal(score.argmax(1),[int(v['primary']) for v in table])
    out=np.zeros((310,15),int)
    for i,r in enumerate(table):
        out[i,list(map(int,r['successful'].split()))]=1
    groups={k:np.array([i for i,s in enumerate(subjects) if s==k]) for k in sorted(set(subjects))}
    assert len(groups)==31 and all(len(m)==10 for m in groups.values())
    names=('original','nearest','flat160','primary')
    act={k:np.array([int(r[k]) for r in table]) for k in names}
    report=dict(worlds=310,distinct_absolute_bytes=len(array.files),distinct_subjects=len(groups),
        distinct_scenes=len(set(i for i,k in subjects)),partitions={},pairs={},policies={})
    sets={'initial_geometry':reduced[ids],'target_FP16':h[1][ids],
        'used_inputs':np.column_stack([full[ids].reshape(310,-1),edge[ids].reshape(310,-1)]),
        'predicted_scores':score,'choice_full':act['primary'][:,None]}
    for tag,values in sets.items():
        keys=[(*k,v.tobytes()) for k,v in zip(subjects,values)]
        report['partitions'][tag]=ceiling(keys,out)
    us,vs=np.array([pair for g in groups.values() for pair in itertools.combinations(g,2)]).T
    diff=(out[us]!=out[vs]).any(1)
    both=out[us].any(1)&out[vs].any(1)
    disjoint=both&~(out[us].astype(bool)&out[vs].astype(bool)).any(1)
    report['pairs']=dict(n=len(us),any_difference=int(diff.sum()),both_solvable=int(both.sum()),
        disjoint=int(disjoint.sum()),subjects_with_disjoint=len(set(subjects[i] for i in us[disjoint])))
    for k,a in act.items():
        good=out[np.arange(310),a].astype(bool)
        report['policies'][k]=dict(success=int(good.sum()),constant_choice_subjects=sum(len(set(a[ix]))==1 for ix in groups.values()),
            switches_on_disjoint=int((disjoint&(a[us]!=a[vs])).sum()),
            solves_both_disjoint=int((disjoint&good[us]&good[vs]).sum()))
    print(report)
    (folder/'reader.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':examine(Path(sys.argv[1]))
