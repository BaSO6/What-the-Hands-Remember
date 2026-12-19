"""Post-hoc paired audit of the earlier cohort. No confidential physics state enters any model."""
import json, csv, itertools, sys
import numpy as np
from pathlib import Path
import baseline as bl
from memory import read, digest
from collections import Counter

def extract_old(root):
    # Only needed when first extracting the public replay inputs.
    pp=root/'predictions_cpu.json'
    d=json.loads(pp.read_text())
    base='extra_trees_all_compact_inverse'
    h=np.load('data/legacy.npz')['sha256'].astype(str)
    assert [x['archives'][base]['sha256'] for x in d['scenes']]==h.tolist()
    out=dict(source=digest(pp.read_bytes()),choices=[x['predictions'][base] for x in d['scenes']])
    Path('data/previous.json').write_text(json.dumps(out,indent=1)+'\n')
    met=[]
    for i in range(len(h)):
        d=json.loads((root/'confirm/private'/f'{i:04}.json').read_text())
        for k in range(3):
            a=out['choices'][i][k]
            r=next(r for r in d['details'] if r['k']==k and r['a']==a)
            met.append([r[z] for z in ('lift','tilt','force','to_others','other_force','max_force')])
    np.savez_compressed('data/legacy_chosen.npz',metrics=np.array(met))

def main():
    if len(sys.argv)>1:extract_old(Path(sys.argv[1]))
    fit_y=np.load('data/dev_y.npz')['y']
    dev=bl.features(read('data/dev.npz'))
    t=bl.fit(dev,fit_y)
    a,x=read('data/legacy.npz')
    test=bl.features((a,x))
    pred=bl.predict(test,t)
    p=pred.argmax(1)
    recorded=json.loads(Path('data/previous.json').read_text())
    assert np.array_equal(p,np.array(recorded['choices']).ravel()),'baseline did not replay'
    ys=np.load('data/legacy_y.npz')
    y=ys['y'].astype(bool)
    met=np.load('data/legacy_chosen.npz')['metrics']
    idx=np.arange(len(y))
    win=y[idx,p]
    fail=~np.take_along_axis(y,a,axis=1).any(1)
    can=y.any(1)
    missed=fail&can&~win
    assert (win.sum(),can.sum(),fail.sum(),(win&fail).sum(),missed.sum())==(159,200,200,81,31)
    # Reordering changes no real probe, and no carried-over state exists.
    X=bl.m.tele_feature(test,True)
    block=(len(test[0]['tele'])-3)//4
    def reord(order):
        xx=X.copy()
        xx[:,3:3+4*block]=X[:,3:3+4*block].reshape(len(y),4,block)[:,order,:].reshape(len(y),-1)
        return t.predict(xx)
    perms=np.stack([reord(o) for o in itertools.permutations(range(4))])
    P=perms.argmax(2);wins=y[idx,P]
    me=perms.mean(0).argmax(1)
    # Second control: canonicalize the same four events in train AND test, refit same model.
    def sorted_rows(rows):
        a=np.array([r['actions'] for r in rows]);x=np.array([r['samples_f'] for r in rows])
        order=a.argsort(1)
        return bl.features((np.take_along_axis(a,order,1),x[np.arange(len(x))[:,None],order]))
    sort=bl.predict(sorted_rows(test),bl.fit(sorted_rows(dev),fit_y)).argmax(1)
    raw=bl.predict(test,bl.fit(dev,fit_y,False),False).argmax(1)
    assert y[idx,raw].sum()==144
    # A conditional intervention holds one action factor fixed.
    D=np.array([0,-40,-20,20,40])
    rows=[]
    for i in np.flatnonzero(missed):
        k=i%3
        u=p[i]
        good=np.flatnonzero(y[i])
        loc=good[good//5==u//5]
        gr=good[good%5==u%5]
        typ={(True,False):'position_only',(False,True):'profile_only',(True,True):'either_alone',(False,False):'both_required'}[bool(len(loc)),bool(len(gr))]
        rank=1+int((pred[i]>pred[i,good].max()).sum())
        lift,tilt,force,other,of,mx=met[i]
        as_str=lambda v:' '.join(str(int(i)) for i in v)
        rows.append(dict(scene=int(i//3),slot=int(k),tried=as_str(a[i]),choice=int(u),cmd_mm=int(D[u%5]),
            profile=int(u//5),repeat=int(u in a[i]),successful=as_str(good),position_change=as_str(loc),
            profile_change=as_str(gr),repair=typ,best_success_rank_ties_shared=rank,score_gap=round(float(pred[i,u]-pred[i,good].max()),5),
            lift_mm=round(lift,3),tilt_deg=round(tilt,3),min_bilateral_N=round(force,4),peak_contact_N=round(mx,4),
            other_motion_mm=round(other,4),other_force_N=round(of,4),history_slips=int(ys['slips'][i]),
            any_probe_contact=int(x[i,:,:,4:6].max()>.2),num_actions_24orders=len(set(P[:,i])),
            wins_24orders=int(wins[:,i].sum()),avg_order_success=int(y[i,me[i]]),sort_success=int(y[i,sort[i]]),
            without_inverse_success=int(y[i,raw[i]])))
    def ctr(key):
        return dict(Counter(str(r[key]) for r in rows))
    def count(arr):
        return int((arr&missed).sum())
    def stats(choice):
        success=y[idx,choice]
        return dict(wins=int(success.sum()),failed_history_wins=int((fail&success).sum()),of31=count(success),
             gains=int((success&~win).sum()),harms=int((win&~success).sum()))
    summary=dict(verified_choices=len(y),train_scenes=len(dev)//3,scenes=len(y)//3,solvable=int(can.sum()),
                 failed_history=int(fail.sum()),failed_history_solvable=int((fail&can).sum()),
                 baseline=stats(p),missed_after_all_failed=int(missed.sum()),all_missed=int((can&~win).sum()),
                 repair=ctr('repair'),repeat=ctr('repeat'),rank=ctr('best_success_rank_ties_shared'),
                 no_lift_60mm=count(met[:,0]<60),no_bilateral_hold=count(met[:,2]<.2),
                 tilt_15deg=count(met[:,1]>=15),no_contact=count(met[:,5]<.2),
                 any_history_contact=ctr('any_probe_contact'),slips=ctr('history_slips'),
                 permutations=dict(changes_choice_total=int((P!=p).any(0).sum()),changes_win_total=int((wins!=win).any(0).sum()),
                        changes_choice_missed=count((P!=p).any(0)),can_flip_missed=count(wins.any(0)),avg_scores=stats(me)),
                 sorted_refit=stats(sort),without_inverse=stats(raw))
    Path('audit').mkdir(exist_ok=True)
    with open('audit/missed31.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
    s=json.dumps(summary,indent=2)
    Path('audit/summary.json').write_text(s+'\n')
    print(s)
if __name__=='__main__':main()
