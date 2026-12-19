"""Post-hoc matching on OLD cases only; physical parameters for diagnosis only.

Policy functions are never fit with these parameters. The 4.2 mm correction was
chosen to describe the development RGB-to-reference bias only. Its value cancels
in pair selection. Changing this number has no effect on any model or decision.
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from memory import read
from action_model import geometry,D,POS

SPLITS={'legacy':('confirm',62190819),'design':('design',19333707),'tuning':('tuning',19333731)}
BASE=Path('development')

def export(old,other):
    table=[]
    for name,(src,seed) in SPLITS.items():
        path=(old if name=='legacy' else other)/src/'private'
        t=np.load(f'data/{name}_y.npz')
        for i,h in enumerate(t['checkpoint']):
            d=json.loads((path/f'{i:04}.json').read_text())
            assert d['seed']==seed and d['i']==i and d['checkpoint']==h.decode()
            assert np.array_equal(d['outcomes'],t['y'][3*i:3*i+3])
            table.extend([dict(split=name,scene=i,slot=k,**d['phys'][k]) for k in range(3)])
    with (BASE/'old_parameters_diagnostic.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        w.writeheader();w.writerows(table)

def stats(name,rows):
    h=read(f'data/{name}.npz')
    a,x,k,r=geometry(h)
    y=np.load(f'data/{name}_y.npz')['y'].astype(bool)
    assert len(rows)==len(y) and [int(z['scene'])*3+int(z['slot']) for z in rows]==list(range(len(y)))
    v=np.array([float(z['dy'])*1000 for z in rows])
    px=r+4.2
    err=np.abs(px-v)
    able=y.any(1)
    group=~np.take_along_axis(y,a,axis=1).any(1)&able
    match=(np.abs(v[:,None]-v)<1.)&(np.abs(px[:,None]-px)<1.)
    match&=(k[:,None]==k[None,:])&(a[:,1,None]==a[None,:,1])
    both=np.triu(match&group[:,None]&group[None,:],1)
    conflict=both&~(y@y.T)
    masks={'all':np.ones(len(y),bool),'solvable_failed':group}
    if name=='legacy':
        p=np.load('predictions_dev/legacy.npz')
        masks['missed31']=group&~y[np.arange(len(y)),p['original']]
    stats={}
    for label,s in masks.items():
        stats[label]=dict(n=int(s.sum()),mae_mm=round(float(err[s].mean()),5),
            p95_abs_mm=round(float(np.quantile(err[s],.95)),5),
            max_abs_mm=round(float(err[s].max()),5),
            nearest_same=int(((abs(px[s,None]-POS)).argmin(1)==(abs(v[s,None]-POS)).argmin(1)).sum()))
        nearest=abs(px[:,None]-POS).argmin(1)
        any_grip=(y&(np.arange(15)%5==nearest[:,None])).any(1)
        stats[label].update(any_grip_at_nearest=int(any_grip[s].sum()),
            slow_nearest=int(y[np.arange(len(y)),nearest+10][s].sum()))
    stats.update(close_pairs=int(both.sum()),disjoint=int(conflict.sum()),
                 distinct_targets_in_conflicts=int(np.any(conflict|conflict.T,axis=0).sum()))
    pairs=[]
    for i,j in zip(*np.where(both)):
        entry=dict(split=name,left=i//3,right=j//3,slot=i%3,probes=' '.join(map(str,a[i])),
                   disjoint=int(conflict[i,j]))
        assert np.array_equal(a[i],a[j])
        for name2,l in [('left',i),('right',j)]:
            entry[name2+'_dy_mm']=round(v[l],5)
            entry[name2+'_rgb_mm']=round(px[l],5)
            entry[name2+'_solves']=' '.join(map(str,np.where(y[l])[0]))
            for tag in ('original','W1I1A1','W0I1A1','W1I0A1','W1I1A0','flat200'):
                entry[name2+'_'+tag]=int(p[tag][l]) if name=='legacy' else ''
        pairs.append(entry)
    return stats,pairs

def main():
    rows=list(csv.DictReader((BASE/'old_parameters_diagnostic.csv').open()))
    pairs=[];parts={}
    for key in SPLITS:
        s,pp=stats(key,[z for z in rows if z['split']==key])
        parts[key]=s;pairs+=pp
        print(key,s)
    with (BASE/'position_pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n');w.writeheader();w.writerows(pairs)
    (BASE/'position_diagnostic.json').write_text(json.dumps(parts,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    if len(sys.argv)>1:export(*map(Path,sys.argv[1:]))
    main()
