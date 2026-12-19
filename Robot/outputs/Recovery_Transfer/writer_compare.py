"""Compare allocations without changing the frozen recovery reader.

This is an explanatory pilot on old cases. Target metrics and materials never
decide which probes the writer performs. The score tables here intentionally
contain no p-values, confidence tests or new-scene acceptance gates.
"""
from pathlib import Path
import argparse,csv,json,itertools
import numpy as np
from memory import read
from action_model import Reader,canonical
from writer_policy import NAMES
from writer_render import scenarios

def inference(folder):
    t=read('data/dev.npz')
    y=np.load('data/dev_y.npz')['y'].astype(float)
    full=Reader().fit(t,y);blind=Reader(I=False).fit(t,y)
    out={}
    for tag in NAMES:
        h=read(folder/(tag+'.npz'))
        assert np.array_equal(canonical(h)[0],h[0])
        direct,(score,_,_)=full.scores(h)
        out[tag]={'full':score,'flat':direct,'no_I':blind.scores(h)[1][0],'tried':h[0]}
    return out

def verify(scores):
    q=np.load('predictions_dev/legacy.npz')
    for key,code in [('full','W1I1A1'),('flat','flat160'),('no_I','W1I0A1')]:
        assert np.array_equal(scores['original'][key][:288].argmax(1),q[code])
    cases=scenarios();location={name:i for i,(name,*_) in enumerate(cases)}
    d=json.loads(Path('twins/results/worlds.json').read_text())
    ix=[];ys=[];ids=[]
    for row in csv.DictReader(open('twins/results/decisions.csv')):
        key=row['id'];r=d[key]
        i=3*(r['scene'] if r['world']=='original' else location[key])+r['slot']
        assert scores['original']['full'][i].argmax()==int(row['primary'])
        assert scores['original']['flat'][i].argmax()==int(row['flat160'])
        ix.append(i);ys.append(r['outcomes']);ids.append((r['scene'],r['slot']))
    assert len(set(ix))==310
    return np.array(ix),np.array(ys,bool),ids

def restricted(Q,keep):
    assert keep.any(1).all()
    return np.where(keep,Q,-np.inf).argmax(1)

def compare(part,scores,ix,y,ids):
    old=scores['original'];n=len(y);j=np.arange(n)
    prior=old['tried'][ix];oc=old['full'][ix].argmax(1);ow=y[j,oc]
    old_fail=~np.take_along_axis(y,prior,axis=1).any(1)
    subjects=np.ones(len(ix),bool)
    rows=[];details=[]
    masks={'all':subjects,'initial_four_fail':old_fail}
    if part=='old':
        miss=old_fail&y.any(1)&~y[j,np.load('predictions_dev/legacy.npz')['original']]
        masks['original_31']=miss
        assert miss.sum()==31 and ow.sum()==177
    else:
        assert ow.sum()==176
        u,v=np.array([(l,r) for l,r in itertools.combinations(range(len(ids)),2) if ids[l]==ids[r]]).T
        disjoint=y[u].any(1)&y[v].any(1)&~(y[u]&y[v]).any(1)
        assert disjoint.sum()==57
        u=u[disjoint];v=v[disjoint]
    for name,a in scores.items():
        test=a['tried'][ix];chosen=a['full'][ix].argmax(1)
        won=y[j,chosen]
        used=(test==chosen[:,None]).any(1)
        failed=~np.take_along_axis(y,test,axis=1).any(1)
        # Same action space for each side, removes all repeats from either history.
        out=np.zeros_like(y,dtype=bool)
        out[j[:,None],prior]=True;out[j[:,None],test]=True
        common=~out
        old_norep=y[j,restricted(old['full'][ix],common)]
        new_norep=y[j,restricted(a['full'][ix],common)]
        clean=old_fail&failed
        for group,sub in masks.items():
            stable=sub&clean
            cnt=lambda z:int((z&sub).sum())
            r=dict(cohort=part,group=group,writer=name,n=int(sub.sum()),solvable=cnt(y.any(1)),
                old=cnt(ow),new=cnt(won),gain=cnt(won&~ow),harm=cnt(ow&~won),
                flat=cnt(y[j,a['flat'][ix].argmax(1)]),no_I=cnt(y[j,a['no_I'][ix].argmax(1)]),
                historical_success=cnt(~failed),won_by_repeating=cnt(won&used),
                won_using_new_action=cnt(won&~used),old_on_joint_fail=cnt(ow&stable),
                new_on_joint_fail=cnt(won&stable),joint_fail_n=int(stable.sum()),
                common_untried_solvable=cnt((y&common).any(1)),old_untried=cnt(old_norep),new_untried=cnt(new_norep))
            if part=='material':
                pairs=sub[u]&sub[v]
                both=stable[u]&stable[v]
                r.update(disjoint=int(pairs.sum()),both_solved=int((won[u]&won[v]&pairs).sum()),
                  disjoint_joint_fail=int(both.sum()),both_solved_joint_fail=int((won[u]&won[v]&both).sum()),
                  old_both_solved_joint_fail=int((ow[u]&ow[v]&both).sum()))
            rows.append(r)
        for i in range(n):
            details.append(dict(cohort=part,world_slot_row=int(ix[i]),scene=ids[i][0],slot=ids[i][1],
               writer=name,probes=' '.join(map(str,test[i])),successes=' '.join(map(str,np.flatnonzero(y[i]))),
               old_action=oc[i],action=chosen[i],success=int(won[i]),repeated=int(used[i]),four_failed=int(failed[i])))
    return rows,details

def run(folder,dest):
    scores=inference(folder)
    ix,labels,ids=verify(scores)
    d=np.load('data/legacy_y.npz')['y'].astype(bool)
    old=compare('old',scores,np.arange(288),d,[divmod(j,3) for j in range(288)])
    grid=compare('material',scores,ix,labels,ids)
    dest.mkdir(exist_ok=True,parents=True)
    for key,rows in [('legacy',old[0]),('materials',grid[0]),('decisions',old[1]+grid[1])]:
        with (dest/(key+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
        if key!='decisions':
            for v in rows:
                if v['group']=='all':print(key,*(v[z] for z in ['writer','new','flat','historical_success','won_by_repeating','joint_fail_n','old_on_joint_fail','new_on_joint_fail','old_untried','new_untried']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,default=Path('writer/inputs'))
    parser.add_argument('--output',type=Path,default=Path('writer/analysis'))
    args=parser.parse_args()
    run(args.inputs,args.output)
