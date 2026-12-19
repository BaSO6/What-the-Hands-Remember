"""Read-only checks for portable data. --raw also rebuilds the derived files in the project."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import fit_selector as fit
from audit_toy import COST, cost_row, decide, fault_bit

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT/name).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def read_json(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def verify_recorded(rows,name):
    old=read_csv(name)
    assert len(rows)==len(old),name
    for new,ref in zip(rows,old):
        assert new.keys()==ref.keys(),name
        for k,v in new.items():
            if str(v)==ref[k]:
                continue
            if k=='scores_json':
                np.testing.assert_allclose(json.loads(v),json.loads(ref[k]),rtol=0,atol=2e-9)
            else:
                np.testing.assert_allclose(float(v),float(ref[k]),rtol=0,atol=2e-9)


def verify_panels():
    panels=read_json('selector_panel.json')
    e=read_json('e1_summary.json')
    g=read_json('gct_summary.json')['panels']['cut40']
    for name,data in panels.items():
        rows=data['rows']
        y=np.array([r['y'] for r in rows])
        t=np.array([r['task'] for r in rows])
        # Best empirical action per information cell, recomputed from the compact matrix.
        totals=[sum(y[z==v].sum(0).max() for v in np.unique(z))
                for z in (np.zeros(len(y)),y[:,0],2*t+y[:,0],np.arange(len(y)))]
        if name=='E1':
            ref=[e['hindsight'][k]['success'] for k in
                 ('constant','native_label','task_and_native_label','world')]
            base=e['native_success']
        else:
            ref=[g['directed']['ceilings'][k]['success'] for k in
                 ('best_fixed','noop_outcome','noop_outcome_task','pointwise')]
            base=g['noop_success']
        assert totals==ref and y[:,0].sum()==base
        print(name,'baseline',base,'hindsight',ref)
    panels['E1_no02']=dict(menu=panels['E1']['menu'],rows=[r for r in panels['E1']['rows'] if r['task']!=2])
    scores,decisions,controls=[],[],[]
    for panel,d in panels.items():
        results,log=fit.score_panel(panel,d)
        scores.extend(results)
        decisions.extend(log)
        if panel.startswith('E1'):
            controls.extend(fit.history_control(panel,d['rows']))
        # Perturb all test outcomes together. Predictions for that fold may not change.
        tasks=np.array([row['task'] for row in d['rows']])
        x=np.array([row['x'] for row in d['rows']])
        y=np.array([row['y'] for row in d['rows']])
        for method,a in [('risk',x[:,-1]),('value',x[:,-1]),('value_history',x.reshape(len(x),-1))]:
            nominal=fit.crossfit(tasks,a,y,method)
            for held in np.unique(tasks):
                changed=y.copy()
                changed[tasks==held]=1-y[tasks==held]
                altered=fit.crossfit(tasks,a,changed,method)
                np.testing.assert_array_equal(altered[tasks==held],nominal[tasks==held])
    verify_recorded(scores,'selector_results.csv')
    verify_recorded(decisions,'selector_decisions.csv')
    verify_recorded(controls,'selector_shuffle.csv')
    verify_recorded(fit.contrasts(decisions,controls),'selector_contrasts.csv')
    print(len(decisions),'out-of-fold choices checked. Held-out outcome flips do not change the fold prediction.')
    print(len(controls)-2,'shuffled histories refit.')


def verify_toy():
    ref={(r['split'],r['method']):r for r in read_csv('toy_metrics.csv') if r['seed']=='pooled'}
    with np.load(ROOT/'toy_snapshot.npz',allow_pickle=False) as f:
        for split in ['shared_prefix','random_occluded']:
            states,filtered,bits=[],[],[]
            for seed in ('3101','3102','3103'):
                b=f[seed+'_'+split+'_belief']
                filtered.append(decide(b,dict(action_failure=f[seed+'_failure'])))
                bits.append(fault_bit(b))
                states.append(f[seed+'_'+split+'_states'])
            s=np.concatenate(states)
            for method,a in [('filter',np.concatenate(filtered)),('fault_bit',np.concatenate(bits)),
                             ('state_oracle',COST[s].argmin(1)),('always_reset',np.full(len(s),3))]:
                row=cost_row(s,a)
                for k,val in row.items():
                    np.testing.assert_allclose(val,float(ref[split,method][k]),atol=1e-10,rtol=0)
                print(split,method,'cost',round(row['cost'],6))


def main():
    if not __debug__:
        raise RuntimeError('Use regular Python without -O so all checks run')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',action='store_true',help='Rebuild results from the original local workspace.')
    if ap.parse_args().raw:
        for cmd in [('audit_toy.py',),('audit_e1.py','--verify-raw'),('audit_gct.py',),
                    ('audit_prefix.py',),('fit_selector.py','--extract')]:
            print('Rebuilding',cmd[0],flush=True)
            subprocess.run([sys.executable,'-B',*cmd],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    manifest=ROOT/'SHA256SUMS.txt'
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            expected,name=line.split('  ',1)
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name
        print('Release file checksums verified.')
    verify_panels()
    verify_toy()
    p=read_json('prefix_summary.json')
    assert len(read_csv('prefix_candidates.csv'))==p['candidate_checkpoint_rows']
    print('All checks passed.')


if __name__=='__main__':
    main()
