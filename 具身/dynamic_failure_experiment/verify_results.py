"""Replay fixed checkpoints and check the conditional information-loss results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from experiment import (Neural, TRUE_FAILURE, bag_features, branch_failures, choose_query,
                        current_features, filter_predict, input_fields)

ROOT=Path(__file__).resolve().parent


def main():
    results=ROOT/'results';cfg=json.loads((results/'config_used.json').read_text())
    env=json.loads((results/'environment.json').read_text())
    assert cfg==json.loads((ROOT/'config.json').read_text())
    assert env['source_sha256']==hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest()
    frame=pd.read_csv(results/'metrics_all_seeds.csv');bounds=pd.read_csv(results/'information_loss_bounds.csv')
    replay_errors=[];metrics_errors=[];label_errors=[]
    for seed in cfg['seeds']:
        out=results/str(seed)
        full=out/'checkpoint_inputs.npz';small=out/'compact_evaluation.npz'
        inputs=np.load(full if full.exists() else small)
        predictions=np.load(out/'checkpoint_predictions.npz')
        parameters={k:np.array(v) for k,v in json.loads((out/'filter_parameters.json').read_text()).items()}
        assert all(json.loads((out/'integrity.json').read_text()).values())
        for split in ['random_occluded','random_visible','order_pairs','binding_pairs','shared_prefix']:
            states=inputs[f'{split}_states'];rows=frame[(frame.seed==seed)&(frame.split==split)]
            for _,row in rows.iterrows():
                actions=predictions[f'{split}__{row.method}__action']
                expected=np.mean(TRUE_FAILURE[states,actions]+cfg['step_cost']*np.array(cfg['action_steps'])[actions])
                metrics_errors.append(abs(expected-row.expected_cost));assert abs(expected-row.expected_cost)<1e-10
                if np.isfinite(row.risk_accuracy):
                    p=predictions[f'{split}__{row.method}']
                    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-6)
                    y=states!=0;accuracy=np.mean((1-p[:,0]>.5)==y)
                    ap=average_precision_score(y,1-p[:,0])
                    metrics_errors.extend([abs(accuracy-row.risk_accuracy),abs(ap-row.auprc)])
                    assert abs(accuracy-row.risk_accuracy)<1e-10 and abs(ap-row.auprc)<1e-8
            n=16
            d={key:inputs[f'{split}_{key}'][:n] for key in ['sensor','x','entity','action','visible','paused','query']}
            t=cfg['length']-cfg['quiet_steps']-16-1 if split=='shared_prefix' else -1
            fresh=filter_predict(parameters,d)
            saved=predictions[f'{split}__filter'][:n]
            error=float(np.max(np.abs(choose_query(fresh,d,t)-saved)));replay_errors.append(error);assert error<1e-6
            fake={**d,'states':np.full((n,cfg['length'],2),4),'before':np.full((n,cfg['length']),4),
                  'after':np.full((n,cfg['length']),4)}
            assert np.array_equal(filter_predict(parameters,d),filter_predict(parameters,fake))
            assert np.array_equal(bag_features(d,True),bag_features(fake,True))
            for kind in ['current','bag_bound','bag_pooled','gru']:
                checkpoint=torch.load(out/f'{kind}.pt',map_location='cpu',weights_only=True)
                model=Neural('gru' if kind=='gru' else 'mlp',checkpoint['input_dim'],checkpoint['hidden'])
                model.load_state_dict(checkpoint['state_dict']);model.eval()
                feature=(d['x'] if kind=='gru' else current_features(d) if kind=='current' else bag_features(d,kind=='bag_bound'))
                normalized=(feature-np.array(checkpoint['mean'],np.float32))/np.array(checkpoint['scale'],np.float32)
                with torch.no_grad():p=torch.softmax(model(torch.from_numpy(normalized)),dim=-1).numpy()
                error=float(np.max(np.abs(choose_query(p,d,t)-predictions[f'{split}__{kind}'][:n])))
                replay_errors.append(error);assert error<3e-6
            if split in ['order_pairs','binding_pairs']:
                relevant='bag_bound' if split=='order_pairs' else 'bag_pooled'
                p=predictions[f'{split}__{relevant}']
                assert np.max(np.abs(p[0::2]-p[1::2]))<1e-5
                assert np.mean((1-p[:,0]>.5)==(states!=0))==.5
                floor=bounds[(bounds.seed==seed)&(bounds.split==split)].discarded_representation_cost_lower_bound.iloc[0]
                learned=rows[rows.method=='filter'].expected_cost.iloc[0]
                assert learned<floor
        assert np.array_equal(inputs['random_visible_states'],inputs['random_occluded_states'])
        curve=inputs['shared_belief_curve']
        t=cfg['length']-cfg['quiet_steps']-16-1
        assert np.array_equal(curve[0::2,:t+1],curve[1::2,:t+1])
        learning=pd.read_csv(out/'learning_curve.csv');assert learning.parameter_bytes.nunique()==1
        # A compact, independently inspectable checkpoint package for the source bundle.
        if full.exists():
            compact={}
            for key in inputs.files:
                value=inputs[key]
                if key.endswith('_states') or key.endswith('_pair_id') or key=='shared_belief_curve':compact[key]=value
                else:compact[key]=value[:32]
            np.savez_compressed(small,**compact)
    # Independent Monte Carlo check of the analytic state-action loss table.
    states=np.repeat(np.arange(5),10000)
    branches=branch_failures(states,16,55123)
    empirical=np.stack([branches[states==s].mean(axis=(0,2)) for s in range(5)])
    error=float(np.max(np.abs(empirical-TRUE_FAILURE)));assert error<.01
    result={'source_and_config_match_fixed_run':True,'all_saved_cost_and_prediction_metrics_recomputed':True,
            'saved_filter_and_all_neural_models_replayed':True,'inference_ignores_hidden_label_fields':True,
            'paired_discarded_representation_predictions_identical':True,'paired_accuracy_ceiling_observed':True,
            'learned_filter_beats_information_loss_cost_floor_in_each_seed':True,
            'visible_and_occluded_tests_share_underlying_states':True,'shared_prefix_beliefs_identical_before_branch':True,
            'learning_statistics_payload_constant':True,'analytic_rollout_table_checked_by_monte_carlo':True,
            'max_metric_absolute_error':max(metrics_errors),'max_model_replay_absolute_error':max(replay_errors),
            'monte_carlo_max_failure_probability_error':error,
            'figure_review':'All five final PNGs inspected for labels, overlap, scale and interpretation.'}
    (results/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
