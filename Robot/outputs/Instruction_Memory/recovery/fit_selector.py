"""Leave out an entire task, then score one choice against each archived branch table.

Run with --extract after audit_gct.py to rebuild the portable panel from source.
Without --extract this script only needs selector_panel.json and NumPy.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parent
ROBOT = OUT.parent.parent
PANEL = OUT/'selector_panel.json'


def extract():
    from audit_gct import ZIP, DIRECTED
    from audit_e1 import ACTIONS, MATRIX
    gct = []
    with ZipFile(ZIP) as z, (OUT/'gct_points.csv').open() as f:
        for r in csv.DictReader(f):
            if r['cut']!='40':
                continue
            feats=[]
            for a in DIRECTED:
                path=f"source01_dev/paired/{r['world']}/cut040/{a}.json.gz"
                branch=json.loads(gzip.decompress(z.read(path)))
                t=branch['rows'][0]
                assert branch['complete'] and branch['success']==int(r[a])
                assert t['step']==40 and branch['episode']==r['world']
                # No action after editing, effect, target, reward, time or future observation.
                feats.append(t['pre']['eef']+t['pre']['gripper_qpos']+t['nominal_action'])
            assert feats[0]==feats[1]==feats[2] and len(feats[0])==12
            gct.append(dict(id=r['world'],task=int(r['task']),cut=40,x=[feats[0]],
                            y=[int(r[k]) for k in ('noop',*DIRECTED)],
                            edits=[0]+[int(r[a+'_edits']) for a in DIRECTED],
                            agrees=bool(int(r['agrees']))))
    assert len(gct)==len({r['id'] for r in gct})==120
    e1=[]
    with np.load(ROBOT/'devnext/input/inputs.npz',allow_pickle=False) as d:
        for i,r in enumerate(json.loads(MATRIX.read_text())):
            assert d['world'][i]==r['world'] and d['clock'][i]==r['trigger_tick']
            path,=(ROBOT/'work/e1/raw/runs').glob('e1_dev40_*/'+r['world']+'/A_native.jsonl')
            with path.open() as f:
                rows=[json.loads(next(f)) for _ in range(r['trigger_tick']+1)][-8:]
            x=[t['proprio'][:3]+t['proprio'][-2:]+t['action'] for t in rows]
            np.testing.assert_array_equal(x,np.column_stack(
                (d['proprio'][i,:,:3],d['proprio'][i,:,-2:],d['action'][i])))
            e1.append(dict(id=r['world'][-6:],task=r['task'],cut=r['trigger_tick'],x=x,
                           y=[r['outcomes'][a]['success'] for a in ACTIONS],
                           edits=[0]+[1]*6,agrees=True))
    obj=dict(E1=dict(menu=ACTIONS,rows=e1),GCT40=dict(menu=['noop',*DIRECTED],rows=gct))
    PANEL.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')


def ridge(x,y,q):
    # Average training MSE + ||weights||^2. Intercept unpenalized, no parameter search.
    m=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-8]=1
    a=(x-m)/sd
    w=np.linalg.solve(a.T@a+len(x)*np.eye(x.shape[1]),a.T@(y-y.mean(0)))
    return y.mean(0)+(q-m)/sd@w


def predict(train_x,train_y,test_x,method):
    delta = train_y-train_y[:,[0]]
    if method=='fixed_train':
        return np.tile(delta.mean(0),(len(test_x),1))
    if method=='risk':
        # One scalar prediction, followed by training-only rescue and harm rates.
        failed=train_y[:,0]==0
        risk=np.clip(ridge(train_x,failed.astype(float),test_x),0,1)[:,None]
        return risk*delta[failed].mean(0)+(1-risk)*delta[~failed].mean(0)
    return ridge(train_x,delta,test_x)


def write(name, records):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def crossfit(task,x,y,method):
    preds=np.full(y.shape,np.nan)
    for held in np.unique(task):
        tr=task!=held
        preds[~tr] = predict(x[tr],y[tr],x[~tr],method)
    assert np.isfinite(preds).all() and np.all(preds[:,0]==0)
    return preds


def score_panel(name,data):
    rows=data['rows']
    menu=data['menu']
    features=np.array([d['x'] for d in rows],float)
    y=np.array([d['y'] for d in rows],int)
    task=np.array([d['task'] for d in rows])
    edits=np.array([d['edits'] for d in rows],int)
    n=len(y)
    assert n==len({d['id'] for d in rows}) and len(set(task))>=9
    assert len(set(np.unique(task,return_counts=True)[1]))==1
    assert np.isfinite(features).all() and np.all((y==0)|(y==1))
    assert np.all((edits>0)|(y==y[:,[0]]))
    tests={'fixed_train':features[:,-1],'risk':features[:,-1],'value':features[:,-1]}
    if features.shape[1]==8:
        tests['value_history']=features.reshape(n,-1)
        tests['repeat_current']=np.tile(features[:,-1],(1,8))
    scores,log=[],[]
    for method,x in tests.items():
        preds=crossfit(task,x,y,method)
        # Scores are finalized before accessing the outcomes of each chosen arm.
        choice=preds.round(10).argmax(1)
        i=np.arange(n)
        base=y[:,0]
        hit=y[i,choice]
        delta=hit-base
        changed=edits[i,choice]>0
        for j,d in enumerate(rows):
            log.append(dict(panel=name,method=method,world=d['id'],held_task=task[j],cut=d['cut'],
                            chosen=menu[choice[j]],estimated_gain=round(preds[j,choice[j]],10),
                            scheduled=int(choice[j]!=0),edited=int(changed[j]),base=base[j],
                            success=hit[j],delta=delta[j],source_agrees=int(d['agrees']),
                            scores_json=json.dumps(np.round(preds[j],10).tolist())))
        masks={'all':np.ones(n,bool)}
        if name=='GCT40':
            masks['source_agrees']=np.array([d['agrees'] for d in rows])
        for subset,mask in masks.items():
            # Sensitivity subset retains exactly the same predictions. No outcome-based refit.
            z=delta[mask]
            ci=['','']
            if subset=='all':
                differences=np.array([delta[task==t].mean() for t in np.unique(task)])
                boots=np.random.default_rng(20261218).choice(differences,(50000,len(differences))).mean(1)
                ci=np.round(np.quantile(100*boots,[.025,.975]),3)
            scores.append(dict(panel=name,subset=subset,method=method,n=len(z),
                               base=base[mask].sum(),success=hit[mask].sum(),
                               scheduled=(choice[mask]!=0).sum(),edited=changed[mask].sum(),
                               rescued=(z>0).sum(),harmed=(z<0).sum(),net=z.sum(),
                               delta_pp=round(100*z.mean(),3),lo_pp=ci[0],hi_pp=ci[1],
                               regret_count=(y.max(1)[mask]-hit[mask]).sum()))
    return scores,log


def history_control(panel,rows):
    x=np.array([d['x'] for d in rows],float)
    y=np.array([d['y'] for d in rows],int)
    task=np.array([d['task'] for d in rows])
    n=len(rows)
    records=[]
    rng=np.random.default_rng(8014)
    # Shuffle the seven past positions separately in every world, holding the
    # current observation fixed. Refit each outer fold after every permutation.
    for j in range(201):
        xj=x.copy()
        if j:
            ix=rng.random((n,7)).argsort(1)
            xj[:,:7]=x[np.arange(n)[:,None],ix]
        estimate=crossfit(task,xj.reshape(n,-1),y,'value_history')
        decisions=estimate.round(10).argmax(1)
        hit=y[np.arange(n),decisions]
        records.append(dict(panel=panel,shuffle=j,success=hit.sum(),
                            rescue=(hit>y[:,0]).sum(),harm=(hit<y[:,0]).sum()))
    return records


def contrasts(decisions, controls):
    records=[]
    for panel in ['E1','E1_no02']:
        block=[r for r in decisions if r['panel']==panel]
        def by_world(key):
            return {r['world']:r for r in block if r['method']==key}
        hist=by_world('value_history')
        for ref in ['value','repeat_current']:
            other=by_world(ref)
            assert set(hist)==set(other)
            d=np.array([hist[w]['success']-other[w]['success'] for w in hist])
            t=np.array([hist[w]['held_task'] for w in hist])
            means=np.array([d[t==j].mean() for j in np.unique(t)])
            intervals=np.random.default_rng(20261218).choice(means,(50000,len(means))).mean(1)
            lo,hi=np.round(np.quantile(100*intervals,[.025,.975]),3)
            permutations=[r['success'] for r in controls if r['panel']==panel and r['shuffle']]
            wins=sum(r['success'] for r in hist.values())
            records.append(dict(panel=panel,reference=ref,history_only_success=(d>0).sum(),
                                reference_only_success=(d<0).sum(),delta_pp=round(100*d.mean(),3),
                                lo_pp=lo,hi_pp=hi,ordered_success=wins,
                                shuffled_mean=np.mean(permutations),
                                shuffled_at_least_ordered=sum(v>=wins for v in permutations),
                                permutations=len(permutations)))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true')
    if parser.parse_args().extract:
        extract()
    result,decisions,controls=[],[],[]
    panels=json.loads(PANEL.read_text())
    e1=panels['E1']
    panels['E1_no02']=dict(menu=e1['menu'],rows=[r for r in e1['rows'] if r['task']!=2])
    for panel,d in panels.items():
        scores,log=score_panel(panel,d)
        result.extend(scores)
        decisions.extend(log)
        if panel.startswith('E1'):
            controls.extend(history_control(panel,d['rows']))
    write('selector_results.csv',result)
    write('selector_decisions.csv',decisions)
    write('selector_shuffle.csv',controls)
    write('selector_contrasts.csv',contrasts(decisions,controls))
    print((OUT/'selector_results.csv').read_text())


if __name__=='__main__':
    main()
