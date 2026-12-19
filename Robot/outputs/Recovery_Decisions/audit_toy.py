#!/usr/bin/env python3
"""Re-score existing DATA8014 histories using only the saved fitted filter and visible inputs.
Requires Python >= 3.10 and NumPy. Does not import the original training pipeline.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent.parent / '具身' / 'dynamic_failure_experiment'
HASHES = {}
# The original manifest covers compact exports. Pin the three local full inputs
# separately and cross-check their labels and beliefs against the signed-off exports.
HASHES.update({
    'results/3101/checkpoint_inputs.npz':'6bdaeac0adaa528d749e50d37e1d3ecc836acd2e5102565522a499fcd54c2ac7',
    'results/3102/checkpoint_inputs.npz':'6e12619d436d2c63e1c36a6a3914d756b94ba1eaf7d7df3d22b07390d2a5d787',
    'results/3103/checkpoint_inputs.npz':'e342d68571a4f0ae773242b1db1f7508c8045a1d16bf389b9dbbb4721095263f'
})
# Normal, weak alignment, weak slip, alignment fault, slip fault. Experiment.py lines 36-37.
FAIL = np.array([[0,.02,.02,.03], [1,.06,1,.03], [1,1,.06,.03],
                 [1,.06,1,.03], [1,1,.06,.03]])
ACT = np.array(['continue', 'realign', 'tighten', 'reset'])
STEPS = np.array([0,3,2,8])
LAMBDA = .05
COST = FAIL + LAMBDA*STEPS


def checked(name):
    file = ROOT / name
    if hashlib.sha256(file.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError('Source checksum mismatch: ' + name)
    return file


def table(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def beliefs(x, q, params):
    """Replay causal updates. Only masked x and query enter. No unmasked sensor, ID or state."""
    n,times,_ = x.shape
    group = [0,1,1,2,3]
    mu, var = params['means'][group], params['variances'][group]
    b = np.zeros((n,2,5))
    b[:,:,0] = 1
    rows = np.arange(n)
    out = np.empty((n,times,5),dtype=np.float32)
    for t in range(times):
        obs = x[:,t]
        who = obs[:,8:10].argmax(1)
        a = obs[:,5:8].argmax(1)
        old = b[rows,who]
        prior = np.einsum('ni,nij->nj',old,params['transition'][a])
        prior = np.where(obs[:,4:5]>0, old, prior)
        log_lik = -.5*np.sum((obs[:,None,:3]-mu)**2/var+np.log(var),axis=2)
        logp = np.log(np.maximum(prior,1e-30)) + np.where(obs[:,3:4]>0,log_lik,0)
        p = np.exp(logp-logp.max(1,keepdims=True))
        b[rows,who] = p/p.sum(1,keepdims=True)
        out[:,t] = b[rows,q]
    return out


def decide(b, model, price=LAMBDA):
    return (b @ model['action_failure'] + price*STEPS).argmin(-1)


def fault_bit(b):
    """One bit persists across the blackout. The encoder itself needs more working memory."""
    return np.where(b[:,1]+b[:,3] >= b[:,2]+b[:,4], 1, 2)


def cost_row(s,a):
    f = FAIL[s,a]
    r = ((s!=0)*(1-f)).mean()
    h = ((s==0)*f).mean()
    exp_success = (1-f).mean()
    np.testing.assert_allclose(exp_success,(s==0).mean()+r-h,atol=1e-10)
    return dict(n=len(s), success=exp_success, extra_steps=STEPS[a].mean(),
                cost=COST[s,a].mean(), rescue_per_episode=r, harm_per_episode=h,
                **{f'n_{name}':int((a==i).sum()) for i,name in enumerate(ACT)})


def paired_ci(diff):
    # Fixed fitted models. Within each of the three runs resample independent generated pairs.
    rng = np.random.default_rng(20261218)
    x = diff.reshape(3,-1,2).mean(2)
    result = []
    for _ in range(100):
        sampled = rng.integers(x.shape[1],size=(100,3,x.shape[1]))
        result.extend(x[np.arange(3)[None,:,None],sampled].mean((1,2)))
    return np.quantile(result,[.025,.975]).tolist()


def main():
    HASHES.update(json.loads((ROOT/'MANIFEST.json').read_text())['files'])
    checked('experiment.py')
    cfg = json.loads(checked('config.json').read_text())
    assert cfg['action_steps']==STEPS.tolist() and cfg['step_cost']==LAMBDA
    assert cfg['seeds']==[3101,3102,3103] and cfg['quiet_steps']==8
    summary, all_parts, curve, detail, portable = [], {}, [], [], {}
    for seed in cfg['seeds']:
        directory = f'results/{seed}/'
        with np.load(checked(directory+'filter_parameters.npz'),allow_pickle=False) as m:
            model = dict(m)
        portable[str(seed)+'_failure'] = model['action_failure']
        with (np.load(checked(directory+'checkpoint_inputs.npz'),allow_pickle=False) as d,
              np.load(checked(directory+'compact_evaluation.npz'),allow_pickle=False) as compact,
              np.load(checked(directory+'checkpoint_predictions.npz'),allow_pickle=False) as pr):
            for key in compact.files:
                if key.startswith(('shared_','random_occluded_')):
                    short = compact[key]
                    np.testing.assert_array_equal(d[key][:len(short)],short)
            for split in ['shared_prefix','random_occluded']:
                x, q = d[split+'_x'], d[split+'_query']
                b = beliefs(x,q,model)
                assert x.shape[1:]==(120,11) and (x[:,112:,3]==0).all()
                np.testing.assert_array_equal(b[:,111],b[:,119])
                n=len(q)
                acts = {f'always_{a}':np.full(n,i) for i,a in enumerate(ACT)}
                acts['filter'] = decide(b[:,111],model)
                acts['fault_bit'] = fault_bit(b[:,111])
                # No label goes into either encoder. The saved labels below are for scoring only.
                s = d[split+'_states']
                if split=='shared_prefix':
                    ids = d['shared_prefix_pair_id']
                    assert n==1200 and np.array_equal(ids,np.repeat(np.arange(600),2))
                    assert (s[::2]==1).all() and (s[1::2]==2).all()
                    assert np.array_equal(q[::2],q[1::2])
                    for v in [x[:,:96],x[:,112:],b[:,:96]]:
                        np.testing.assert_array_equal(v[::2],v[1::2])
                    assert (x[:,96:112,3]==1).all()
                    np.testing.assert_allclose(b,d['shared_belief_curve'],rtol=0,atol=1e-6)
                    np.testing.assert_array_equal(decide(b[:,95],model),pr['shared_prefix__filter__action'])
                    # Archive stores weak labels 1/2 at t=95. At t=111-119 the generator uses
                    # 3/4. The corresponding failure probabilities and costs are identical.
                    np.testing.assert_array_equal(FAIL[s],FAIL[s+2])
                    s=s+2
                    acts['before_evidence'] = decide(b[:,95],model)
                    acts['fault_bit_swapped'] = acts['fault_bit'].reshape(-1,2)[:,::-1].reshape(-1)
                    for t in range(95,112):
                        for rule,a in [('filter',decide(b[:,t],model)),('fault_bit',fault_bit(b[:,t]))]:
                            curve.append(dict(seed=seed,t=t,k=t-95,rule=rule,**cost_row(s,a)))
                    for i in range(n):
                        detail.append(dict(seed=seed,pair_id=int(ids[i]),member=i%2,scoring_state=int(s[i]),
                                           **{k:ACT[a[i]] for k,a in acts.items() if not k.startswith('always_')},
                                           filter_cost=COST[s[i],acts['filter'][i]],
                                           bit_cost=COST[s[i],acts['fault_bit'][i]]))
                else:
                    assert n==2000
                    np.testing.assert_array_equal(acts['filter'],pr[split+'__filter__action'])
                    for name in ['current','gru','bag_bound','filter_order_corrupted','filter_binding_corrupted']:
                        acts[name]=decide(pr[split+'__'+name],model)
                        np.testing.assert_array_equal(acts[name],pr[split+'__'+name+'__action'])
                acts['state_oracle']=COST[s].argmin(1)
                portable[f'{seed}_{split}_states']=s
                portable[f'{seed}_{split}_belief']=b[:,111]
                for method,a in acts.items():
                    summary.append(dict(seed=seed,split=split,method=method,**cost_row(s,a)))
                    all_parts.setdefault((split,method),[]).append((s,a))
    concat = {}
    for key,parts in all_parts.items():
        s,a = concat[key] = tuple(np.concatenate(values) for values in zip(*parts))
        summary.append(dict(seed='pooled',split=key[0],method=key[1],**cost_row(s,a)))
    table('toy_metrics.csv',summary)
    table('toy_evidence.csv',curve)
    table('toy_decisions.csv',detail)
    np.savez_compressed(OUT/'toy_snapshot.npz',**portable)
    comparisons = {}
    for rule in ['filter','fault_bit']:
        s,a=concat['shared_prefix',rule]
        diff = COST[s,3] - COST[s,a]
        comparisons[rule] = dict(mean_cost_saved_vs_reset=float(diff.mean()),
                                 pair_bootstrap_95=paired_ci(diff),
                                 oracle_action_matches=int((a==COST[s].argmin(1)).sum()))
    # Cost of knowing the fault family exactly versus a single action for the balanced pair.
    sensitivity=[]
    for price in sorted(set(cfg['step_cost_grid']+[.005,.006,.01])):
        c=FAIL[3:]+price*STEPS
        common = c.mean(0)
        sensitivity.append(dict(step_price=price,best_common=ACT[common.argmin()],
                                common_cost=common.min(),alignment=ACT[c[0].argmin()],
                                slip=ACT[c[1].argmin()],informed_cost=c.min(1).mean(),
                                cost_gap=common.min()-c.min(1).mean()))
    table('toy_cost_sensitivity.csv',sensitivity)
    result=dict(pairs=1800, ordinary=6000, controls='Causal re-evaluation, fixed fitted models, no new rollouts',
                identical_visible_intervals='0..95 and 112..119 (zero based), within each pair',
                query_and_original_filter_checked=True, price=LAMBDA, paired_comparisons=comparisons,
                rates='Analytic expectations under the archived simulator law. No charge for observed prefix.',
                boot='10,000 pair resamples stratified by training seed. No training uncertainty.')
    (OUT/'toy_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
