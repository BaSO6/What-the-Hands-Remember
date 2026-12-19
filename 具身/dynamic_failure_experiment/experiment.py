"""Dynamic, partially observed, object-bound failure-path diagnostic.

Finite-state abstraction; no claim of real robot physics. See PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parent
MU = np.array([[0, 0, 0], [.25, .25, .30], [.25, .25, .30], [.70, -.10, .40], [-.10, .70, .40]])
EMISSION_GROUP = np.array([0, 1, 1, 2, 3])
T0 = np.array([[.94,.03,.03,0,0], [0,.72,0,.28,0], [0,0,.72,0,.28],
               [0,0,0,1,0], [0,0,0,0,1]], dtype=float)
TRUE_TRANSITIONS = np.stack([T0.copy(), T0.copy(), T0.copy()])
for action, family, weak in [(1,[1,3],1),(2,[2,4],2)]:
    TRUE_TRANSITIONS[action,0] = 0
    TRUE_TRANSITIONS[action,0,0] = .98
    TRUE_TRANSITIONS[action,0,weak] = .02
    for state in family:
        TRUE_TRANSITIONS[action,state] = 0
        TRUE_TRANSITIONS[action,state,0] = .94
        TRUE_TRANSITIONS[action,state,state] = .06
TRUE_FAILURE = np.array([[0,.02,.02,.03], [1,.06,1,.03], [1,1,.06,.03],
                         [1,.06,1,.03], [1,1,.06,.03]])


def input_fields(data):
    n, length = data["entity"].shape
    time_fraction = np.broadcast_to(np.arange(length)[None,:] / (length-1), (n,length))
    x = np.concatenate([data["sensor"] * data["visible"][:,:,None],
                        data["visible"][:,:,None], data["paused"][:,:,None],
                        np.eye(3)[data["action"]], np.eye(2)[data["entity"]],
                        time_fraction[:,:,None]], axis=-1)
    data["x"] = x.astype(np.float32)
    return data


def generate(seed, n, cfg, occluded=None):
    rng = np.random.default_rng(seed)
    length = cfg["length"]
    entity = (rng.integers(0,2,(n,1)) + np.arange(length)[None,:]) % 2
    action = rng.choice(3, (n,length), p=[.86,.07,.07])
    visible = rng.random((n,length)) > .05
    paused = np.broadcast_to(np.arange(length)[None,:] >= length-cfg["quiet_steps"], (n,length)).copy()
    hide = (rng.random(n)<.5) if occluded is None else np.full(n,occluded)
    visible[paused & hide[:,None]] = False
    action[paused] = 0
    states = np.zeros((n,2), dtype=np.int64)
    before = np.zeros((n,length), dtype=np.int64)
    after = np.zeros_like(before)
    history = np.zeros((n,length,2), dtype=np.int64)
    sensor = np.empty((n,length,3), dtype=np.float32)
    rows = np.arange(n)
    for t in range(length):
        old = states[rows,entity[:,t]]
        before[:,t] = old
        probabilities = TRUE_TRANSITIONS[action[:,t],old]
        u = rng.random(n)
        new = np.sum(u[:,None] > np.cumsum(probabilities,axis=1),axis=1).clip(0,4)
        new = np.where(paused[:,t],old,new)
        states[rows,entity[:,t]] = new
        after[:,t] = new
        history[:,t] = states
        sensor[:,t] = MU[new] + rng.normal(0,cfg["observation_std"],(n,3))
    data = {"sensor":sensor,"visible":visible,"paused":paused,"entity":entity,
            "action":action,"before":before,"after":after,"states":history,
            "query":rng.integers(0,2,n),"ids":seed*100_000+np.arange(n,dtype=np.int64)}
    return input_fields(data)


def terminal_state(data, t=-1):
    return data["states"][np.arange(len(data["query"])),t,data["query"]]


def visibility_variant(base, hide, cfg):
    data = {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in base.items()}
    data["visible"][:,-cfg["quiet_steps"]:] = not hide
    return input_fields(data)


def matched_histories(seed, pairs, cfg, kind):
    """Positive-probability controlled event blocks; final labels follow state execution."""
    rng = np.random.default_rng(seed)
    n, length = 2*pairs,cfg["length"]
    block, quiet = 16,cfg["quiet_steps"]
    prefix = length-2*block-quiet
    sensor = np.zeros((n,length,3),np.float32)
    entity = np.broadcast_to(np.arange(length)%2,(n,length)).copy()
    action = np.zeros((n,length),np.int64)
    visible = np.ones((n,length),bool); visible[:,-quiet:] = False
    paused = np.zeros((n,length),bool); paused[:,-quiet:] = True
    history = np.zeros((n,length,2),np.int64)
    before = np.zeros((n,length),np.int64); after = np.zeros_like(before)
    query = np.repeat(rng.integers(0,2,pairs),2)
    pair_id = np.repeat(np.arange(pairs),2)
    for p in range(pairs):
        q = int(query[2*p])
        family = int(rng.integers(0,2))
        weak, full, repair = (1,3,1) if family==0 else (2,4,2)
        base_noise = rng.normal(0,cfg["observation_std"],(prefix,3)).astype(np.float32)
        suffix_noise = rng.normal(0,cfg["observation_std"],(quiet,3)).astype(np.float32)
        fault_states = np.array([weak]*4+[full]*(block-4))
        fault = MU[fault_states] + rng.normal(0,cfg["observation_std"],(block,3))
        normal = rng.normal(0,cfg["observation_std"],(block,3))
        shared = MU[weak] + rng.normal(0,cfg["observation_std"],(block,3))
        branch_noise = rng.normal(0,cfg["observation_std"],(block,3))
        for v in range(2):
            i=2*p+v
            sensor[i,:prefix] = base_noise
            sensor[i,-quiet:] = suffix_noise
            current=np.zeros(2,dtype=np.int64)
            if kind=="order":
                blocks=[("fault",fault,fault_states,q,0),("repair",normal,np.zeros(block,int),q,repair)]
                if v: blocks=blocks[::-1]
            elif kind=="binding":
                fault_obj=q if v==0 else 1-q
                repair_obj=1-q if v==0 else q
                blocks=[("fault",fault,fault_states,fault_obj,0),
                        ("repair",normal,np.zeros(block,int),repair_obj,repair)]
            elif kind=="shared":
                weak_v, full_v=(1,3) if v==0 else (2,4)
                blocks=[("weak",shared,np.full(block,weak_v),q,0),
                        ("branch",MU[full_v]+branch_noise,np.full(block,full_v),q,0)]
            else: raise ValueError(kind)
            for b,(_,values,states,obj,act) in enumerate(blocks):
                lo=prefix+b*block
                sensor[i,lo:lo+block]=values
                entity[i,lo:lo+block]=obj
                action[i,lo]=act
                for j,s in enumerate(states):
                    t=lo+j
                    before[i,t]=current[obj]
                    current[obj]=s
                    after[i,t]=s
                    history[i,t]=current
            for t in range(prefix+2*block,length):
                before[i,t]=current[entity[i,t]]
                after[i,t]=current[entity[i,t]]
                history[i,t]=current
    data={"sensor":sensor,"entity":entity,"action":action,"visible":visible,"paused":paused,
          "states":history,"before":before,"after":after,"query":query,
          "ids":seed*100_000+np.arange(n,dtype=np.int64),"pair_id":pair_id,
          "shared_checkpoint":prefix+block-1}
    return input_fields(data)


def current_features(d):
    n,t,_=d["x"].shape
    repeated=np.broadcast_to(d["x"][:,:,None,:],(n,t,2,d["x"].shape[-1]))
    query=np.broadcast_to(np.eye(2)[None,None,:,:],(n,t,2,2))
    return np.concatenate([repeated,query],axis=-1).astype(np.float32)


def bag_features(d,bound=True):
    n,length=d["entity"].shape
    outputs=[]
    for q in range(2):
        mask=d["visible"] & ((d["entity"]==q) if bound else np.ones((n,length),bool))
        values=d["sensor"].astype(np.float64)
        counts=np.cumsum(mask,axis=1)
        den=np.maximum(counts,1)
        total=np.cumsum(values*mask[:,:,None],axis=1)
        squares=np.cumsum(values**2*mask[:,:,None],axis=1)
        mean=total/den[:,:,None]
        std=np.sqrt(np.maximum(squares/den[:,:,None]-mean**2,0))
        maximum=np.maximum.accumulate(np.where(mask[:,:,None],values,-1e6),axis=1)
        minimum=np.minimum.accumulate(np.where(mask[:,:,None],values,1e6),axis=1)
        maximum=np.where(counts[:,:,None]>0,maximum,0)
        minimum=np.where(counts[:,:,None]>0,minimum,0)
        events=(d["entity"]==q) if bound else np.ones((n,length),bool)
        action_counts=np.stack([np.cumsum(events*(d["action"]==a)*~d["paused"],axis=1)/length for a in range(3)],axis=-1)
        extras=current_features(d)[:,:,q]
        outputs.append(np.concatenate([mean,std,maximum,minimum,counts[:,:,None]/length,action_counts,extras],axis=-1))
    return np.stack(outputs,axis=2).astype(np.float32)


def branch_failures(states,repeats,seed):
    """Run correction then eight load steps with common random draws across actions."""
    rng=np.random.default_rng(seed)
    n=len(states)
    u=rng.random((n,repeats))
    outcomes=np.zeros((n,4,repeats),np.float32)
    for action in range(4):
        s=np.broadcast_to(states[:,None],(n,repeats)).copy()
        if action in [1,2]:
            family=np.isin(s,[1,3] if action==1 else [2,4])
            normal=s==0
            s=np.where(family & (u<.94),0,s)
            s=np.where(normal & (u<.02),1 if action==1 else 2,s)
        elif action==3:
            s=np.where(u<.97,0,1)
        for step in range(8):
            progress=rng.random((n,repeats))<.4
            s=np.where((s==1)&progress,3,s)
            s=np.where((s==2)&progress,4,s)
        outcomes[:,action]=(s!=0)
    return outcomes


def fit_filter(train, cfg, branch_seed):
    means=np.zeros((4,3)); variances=np.ones((4,3))
    for g in range(4):
        mask=(EMISSION_GROUP[train["after"]]==g)&train["visible"]
        samples=train["sensor"][mask]
        if len(samples):
            means[g]=samples.mean(axis=0)
            variances[g]=np.maximum(samples.var(axis=0),.10)
    allowed=TRUE_TRANSITIONS>0
    counts=.5*allowed.astype(float)
    for a in range(3):
        valid=(train["action"]==a)&~train["paused"]
        np.add.at(counts[a],(train["before"][valid],train["after"][valid]),1)
    transition=counts/counts.sum(axis=2,keepdims=True)
    states=terminal_state(train)
    outcomes=branch_failures(states,cfg["rollout_repeats"],branch_seed)
    failure=np.full((5,4),.5)
    for s in range(5):
        sample=outcomes[states==s]
        if len(sample): failure[s]=(sample.sum(axis=(0,2))+1)/(len(sample)*cfg["rollout_repeats"]+2)
    return {"means":means,"variances":variances,"transition":transition,
            "action_failure":failure,"transition_counts":counts}


def filter_predict(model,d,corrupt_binding=False,seed=0):
    n,length=d["entity"].shape
    belief=np.zeros((n,2,5));belief[:,:,0]=1
    result=np.zeros((n,length,2,5),np.float32)
    rows=np.arange(n)
    entity=d["entity"].copy()
    if corrupt_binding: entity ^= np.random.default_rng(seed).integers(0,2,entity.shape)
    mean=model["means"][EMISSION_GROUP]; var=model["variances"][EMISSION_GROUP]
    for t in range(length):
        old=belief[rows,entity[:,t]]
        predicted=np.einsum('ni,nij->nj',old,model["transition"][d["action"][:,t]])
        predicted=np.where(d["paused"][:,t,None],old,predicted)
        loglike=-.5*np.sum((d["sensor"][:,t,None,:]-mean[None,:,:])**2/var[None,:,:]+np.log(var[None,:,:]),axis=2)
        loglike=np.where(d["visible"][:,t,None],loglike,0)
        logp=np.log(np.maximum(predicted,1e-30))+loglike
        logp-=logp.max(axis=1,keepdims=True)
        posterior=np.exp(logp);posterior/=posterior.sum(axis=1,keepdims=True)
        belief[rows,entity[:,t]]=posterior
        result[:,t]=belief
    return result


class Neural(nn.Module):
    def __init__(self,kind,input_dim,hidden):
        super().__init__();self.kind=kind
        if kind=='gru':
            self.encoder=nn.GRU(input_dim,hidden,batch_first=True)
            self.head=nn.Linear(hidden,10)
        else:
            self.encoder=nn.Sequential(nn.Linear(input_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
            self.head=nn.Linear(hidden,5)
    def forward(self,x):
        if self.kind=='gru':
            h,_=self.encoder(x)
            return self.head(h).reshape(*h.shape[:2],2,5)
        return self.head(self.encoder(x))


def fit_neural(kind,features_train,features_dev,train,dev,cfg,seed,out):
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    dim=features_train.shape[-1]
    axes=tuple(range(features_train.ndim-1))
    mean=features_train.mean(axis=axes);scale=np.maximum(features_train.std(axis=axes),1e-4)
    hidden=cfg['gru_hidden'] if kind=='gru' else cfg['mlp_hidden']
    model=Neural('gru' if kind=='gru' else 'mlp',dim,hidden)
    if kind=='gru':
        xt=torch.from_numpy((features_train-mean)/scale)
        yt=torch.from_numpy(train['states'])
        xd=torch.from_numpy((features_dev-mean)/scale)
        yd=torch.from_numpy(dev['states'])
        batch=cfg['neural_batch_size']
    else:
        xt=torch.from_numpy(((features_train[:,3::4]-mean)/scale).reshape(-1,dim))
        yt=torch.from_numpy(train['states'][:,3::4].reshape(-1))
        xd=torch.from_numpy(((features_dev[:,3::4]-mean)/scale).reshape(-1,dim))
        yd=torch.from_numpy(dev['states'][:,3::4].reshape(-1))
        batch=2048
    opt=torch.optim.Adam(model.parameters(),lr=cfg['neural_learning_rate'])
    best_loss=np.inf;best=None;best_epoch=0;stale=0;history=[]
    rng=torch.Generator().manual_seed(seed)
    loss_fn=nn.CrossEntropyLoss()
    for epoch in range(1,cfg['neural_epochs']+1):
        model.train();order=torch.randperm(len(xt),generator=rng);losses=[]
        for start in range(0,len(xt),batch):
            idx=order[start:start+batch];opt.zero_grad()
            logits=model(xt[idx]);loss=loss_fn(logits.reshape(-1,5),yt[idx].reshape(-1))
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            parts=[]
            for start in range(0,len(xd),256 if kind=='gru' else 8192):
                stop=start+(256 if kind=='gru' else 8192)
                logits=model(xd[start:stop]);parts.append((float(loss_fn(logits.reshape(-1,5),yd[start:stop].reshape(-1))),len(xd[start:stop])))
            val=sum(v*n for v,n in parts)/sum(n for _,n in parts)
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'development_loss':val})
        if val<best_loss-1e-5:
            best_loss=val;best=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if epoch==1 or epoch%10==0:print(f'  {kind} epoch {epoch}: dev={val:.4f}',flush=True)
        if stale>=cfg['neural_patience']:break
    model.load_state_dict(best);model.eval()
    torch.save({'state_dict':best,'mean':mean.tolist(),'scale':scale.tolist(),'kind':kind,
                'input_dim':dim,'hidden':hidden,'selected_epoch':best_epoch},out/f'{kind}.pt')
    (out/f'{kind}_history.json').write_text(json.dumps(history,indent=2))
    def predict(features):
        values=(features-mean)/scale
        if kind=='gru':
            batches=[]
            with torch.no_grad():
                for start in range(0,len(values),128):
                    batches.append(torch.softmax(model(torch.from_numpy(values[start:start+128])),dim=-1).numpy())
            return np.concatenate(batches)
        shape=values.shape[:-1];flat=values.reshape(-1,dim);batches=[]
        with torch.no_grad():
            for start in range(0,len(flat),8192):
                batches.append(torch.softmax(model(torch.from_numpy(flat[start:start+8192])),dim=-1).numpy())
        return np.concatenate(batches).reshape(*shape,5)
    return predict,{'selected_epoch':best_epoch,'development_loss':best_loss,
                    'parameters':sum(p.numel() for p in model.parameters()),
                    'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters())}


def choose_query(predictions,data,t=-1):
    return predictions[np.arange(len(data['query'])),t,data['query']]


def calibrate(p,states,alpha):
    scores=np.sort((1-p[:,0])[states==0]);allowed=int(np.floor(alpha*len(scores)))
    threshold=float(scores[len(scores)-allowed-1])
    assert np.mean(scores>threshold)<=alpha+1e-12
    return threshold


def policy(p,estimated_failure,cfg,cost=None,hard=False):
    if hard:p=np.eye(5)[p.argmax(axis=1)]
    coefficient=cfg['step_cost'] if cost is None else cost
    loss=p@estimated_failure+coefficient*np.array(cfg['action_steps'])[None,:]
    return loss.argmin(axis=1)


def decision_metrics(actions,states,branches,cfg):
    rows=np.arange(len(states));failure=TRUE_FAILURE[states,actions]
    sampled=branches[rows,actions].mean(axis=1)
    steps=np.array(cfg['action_steps'])[actions]
    return {'expected_success':float(np.mean(1-failure)),'branch_success':float(np.mean(1-sampled)),
            'mean_extra_steps':float(steps.mean()),'expected_cost':float(np.mean(failure+cfg['step_cost']*steps)),
            'branch_cost':float(np.mean(sampled+cfg['step_cost']*steps)),
            'continue_rate':float(np.mean(actions==0)),'realign_rate':float(np.mean(actions==1)),
            'tighten_rate':float(np.mean(actions==2)),'reset_rate':float(np.mean(actions==3))}


def evaluate(p,states,threshold,actions,branches,cfg):
    risk=1-p[:,0];y=states!=0
    alarm=risk>threshold
    return {'episodes':len(states),'failure_prevalence':float(y.mean()),
            'auprc':float(average_precision_score(y,risk)),
            'auroc':float(roc_auc_score(y,risk)) if len(np.unique(y))>1 else float('nan'),
            'brier':float(brier_score_loss(y,risk)),
            'risk_accuracy':float(np.mean((risk>.5)==y)),
            'mechanism_accuracy':float(np.mean(p.argmax(axis=1)==states)),
            'state_nll':float(-np.log(np.maximum(p[np.arange(len(states)),states],1e-12)).mean()),
            'checkpoint_fpr':float(alarm[~y].mean()) if (~y).any() else float('nan'),
            'checkpoint_recall':float(alarm[y].mean()) if y.any() else float('nan'),
            'threshold':threshold,**decision_metrics(actions,states,branches,cfg)}


def subset(data,size):
    n=len(data['query']);return {k:v[:size] if isinstance(v,np.ndarray) and v.shape[0]==n else v for k,v in data.items()}


def reordered_checkpoint(data,seed):
    changed={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in data.items()}
    n,length=data['entity'].shape;rng=np.random.default_rng(seed)
    for i in range(n):
        indices=np.flatnonzero(~data['paused'][i]);permutation=rng.permutation(indices)
        for key in ['sensor','entity','action','visible']:
            changed[key][i,indices]=data[key][i,permutation]
    return input_fields(changed)


def integrity(data,cfg):
    ids=np.concatenate([d['ids'] for d in data.values()])
    assert len(np.unique(ids))==len(ids)
    order=data['order_pairs'];binding=data['binding_pairs'];shared=data['shared_prefix']
    f=bag_features(order,True)[:,-1]
    assert np.max(np.abs(f[0::2]-f[1::2]))<1e-6
    f=bag_features(binding,False)[:,-1]
    assert np.max(np.abs(f[0::2]-f[1::2]))<1e-6
    assert np.all((terminal_state(order)[0::2]==0)!=(terminal_state(order)[1::2]==0))
    assert np.all((terminal_state(binding)[0::2]==0)!=(terminal_state(binding)[1::2]==0))
    t=shared['shared_checkpoint']
    assert np.array_equal(shared['x'][0::2,:t+1],shared['x'][1::2,:t+1])
    assert np.array_equal(shared['query'][0::2],shared['query'][1::2])
    train=subset(data['train'],32)
    changed=copy.deepcopy(train);changed['sensor'][:,50:]+=100;changed=input_fields(changed)
    for bound in [True,False]:
        assert np.array_equal(bag_features(train,bound)[:,:50],bag_features(changed,bound)[:,:50])
    return {'whole_episode_splits_disjoint':True,'order_pairs_equal_order_free_features':True,
            'binding_pairs_equal_unbound_features':True,'paired_opposite_labels_from_executed_states':True,
            'shared_prefix_inputs_identical_before_branch':True,'bag_prefix_causality':True,
            'input_schema_has_no_hidden_state_or_outcome_field':True}


def run_seed(seed,cfg,output):
    started=time.perf_counter();out=output/str(seed);out.mkdir(parents=True,exist_ok=True)
    data={'train':generate(seed*20,cfg['train_episodes'],cfg),
          'development':generate(seed*20+1,cfg['development_episodes'],cfg),
          'calibration':generate(seed*20+2,cfg['calibration_episodes'],cfg),
          'random_occluded':generate(seed*20+3,cfg['test_episodes'],cfg,True),
          'random_visible':generate(seed*20+4,cfg['test_episodes'],cfg,False),
          'order_pairs':matched_histories(seed*20+5,cfg['matched_pairs'],cfg,'order'),
          'binding_pairs':matched_histories(seed*20+6,cfg['matched_pairs'],cfg,'binding'),
          'shared_prefix':matched_histories(seed*20+7,cfg['shared_prefix_pairs'],cfg,'shared')}
    # Visible and occluded cases differ only in the final visibility mask, not in physical history.
    data['random_visible']=visibility_variant(data['random_occluded'],False,cfg)
    data['random_visible']['ids']=np.array(data['random_visible']['ids'])+10_000_000_000
    checks=integrity(data,cfg);print(f'Seed {seed}: paired and causal integrity checks passed',flush=True)
    model=fit_filter(data['train'],cfg,seed*100)
    np.savez(out/'filter_parameters.npz',**model)
    parameters={k:v.tolist() for k,v in model.items()}
    (out/'filter_parameters.json').write_text(json.dumps(parameters,indent=2))
    metadata={'filter':{'parameter_bytes':sum(v.nbytes for v in model.values()),
                        'belief_float64_bytes':2*5*8,'history_storage_bytes':0}}
    predictors={}
    for kind,feature_function in [('current',current_features),('bag_bound',lambda d:bag_features(d,True)),
                                  ('bag_pooled',lambda d:bag_features(d,False)),('gru',lambda d:d['x'])]:
        predict,info=fit_neural(kind,feature_function(data['train']),feature_function(data['development']),
                               data['train'],data['development'],cfg,seed,out)
        predictors[kind]=(predict,feature_function);metadata[kind]=info
    rows=[];saved={};checkpoints={};policy_rows=[];learning=[]
    cal_states=terminal_state(data['calibration'])
    predictions={'filter':filter_predict(model,data['calibration'])}
    for kind,(predict,feature) in predictors.items():predictions[kind]=predict(feature(data['calibration']))
    thresholds={name:calibrate(choose_query(p,data['calibration']),cal_states,cfg['false_alarm_target']) for name,p in predictions.items()}
    dev_states=terminal_state(data['development'])
    constant_values=TRUE_FAILURE[dev_states].mean(axis=0)+cfg['step_cost']*np.array(cfg['action_steps'])
    best_constant=int(constant_values.argmin())
    for index,name in enumerate(['random_occluded','random_visible','order_pairs','binding_pairs','shared_prefix']):
        d=data[name];t=d.get('shared_checkpoint',-1) if name=='shared_prefix' else -1
        states=terminal_state(d,t);branches=branch_failures(states,cfg['rollout_repeats'],seed*100+index+1)
        all_predictions={'filter':filter_predict(model,d)}
        for kind,(predict,feature) in predictors.items():all_predictions[kind]=predict(feature(d))
        if name in ['random_occluded','random_visible']:
            all_predictions['filter_binding_corrupted']=filter_predict(model,d,True,seed*1000+index)
            all_predictions['filter_order_corrupted']=filter_predict(model,reordered_checkpoint(d,seed*1000+index+100))
        selected={method:choose_query(p,d,t) for method,p in all_predictions.items()}
        selected['filter_hard_argmax']=np.eye(5)[selected['filter'].argmax(axis=1)]
        for method,p in selected.items():
            threshold=thresholds.get(method,thresholds['filter'])
            actions=policy(p,model['action_failure'],cfg)
            rows.append({'seed':seed,'split':name,'method':method,
                         **evaluate(p,states,threshold,actions,branches,cfg)})
            saved[f'{name}__{method}']=p.astype(np.float32)
            saved[f'{name}__{method}__action']=actions
            for coefficient in cfg['step_cost_grid']:
                a=policy(p,model['action_failure'],cfg,cost=coefficient)
                losses=TRUE_FAILURE[states,a]+coefficient*np.array(cfg['action_steps'])[a]
                policy_rows.append({'seed':seed,'split':name,'method':method,'step_cost':coefficient,
                                    'mean_cost':float(losses.mean())})
        for a,label in [(0,'always_continue'),(1,'always_realign'),(2,'always_tighten'),(3,'always_reset'),
                        (best_constant,'development_best_constant')]:
            actions=np.full(len(states),a)
            rows.append({'seed':seed,'split':name,'method':label,**decision_metrics(actions,states,branches,cfg)})
            saved[f'{name}__{label}__action']=actions
        oracle=(TRUE_FAILURE[states]+cfg['step_cost']*np.array(cfg['action_steps'])[None,:]).argmin(axis=1)
        rows.append({'seed':seed,'split':name,'method':'state_oracle',**decision_metrics(oracle,states,branches,cfg)})
        saved[f'{name}__state_oracle__action']=oracle
        checkpoints[f'{name}_states']=states;checkpoints[f'{name}_query']=d['query']
        checkpoints[f'{name}_sensor']=d['sensor'];checkpoints[f'{name}_x']=d['x']
        checkpoints[f'{name}_entity']=d['entity'];checkpoints[f'{name}_action']=d['action']
        checkpoints[f'{name}_visible']=d['visible'];checkpoints[f'{name}_paused']=d['paused']
        checkpoints[f'{name}_pair_id']=d.get('pair_id',np.arange(len(states)))
        if name=='shared_prefix':
            p=all_predictions['filter'][np.arange(len(d['query'])),:,d['query']]
            checkpoints['shared_belief_curve']=p
        if name in ['order_pairs','binding_pairs']:
            relevant='bag_bound' if name=='order_pairs' else 'bag_pooled'
            assert np.max(np.abs(selected[relevant][0::2]-selected[relevant][1::2]))<1e-5
            checks[f'{name}_discarded_representation_predictions_identical']=True
    for size in cfg['learning_sizes']:
        if size>len(data['train']['query']):continue
        learned=fit_filter(subset(data['train'],size),cfg,seed*100+999)
        d=data['random_occluded'];p=choose_query(filter_predict(learned,d),d)
        states=terminal_state(d);actions=policy(p,learned['action_failure'],cfg)
        learning.append({'seed':seed,'training_episodes':size,'auprc':average_precision_score(states!=0,1-p[:,0]),
                         'expected_cost':float(np.mean(TRUE_FAILURE[states,actions]+cfg['step_cost']*np.array(cfg['action_steps'])[actions])),
                         'parameter_bytes':sum(v.nbytes for v in learned.values())})
    # Check prefix causality for the actual fitted recurrent/filter models.
    original=subset(data['random_occluded'],16);changed=copy.deepcopy(original)
    changed['sensor'][:,50:]+=20;changed=input_fields(changed)
    assert np.allclose(filter_predict(model,original)[:,:50],filter_predict(model,changed)[:,:50],atol=1e-7)
    predict,feature=predictors['gru']
    assert np.allclose(predict(feature(original))[:,:50],predict(feature(changed))[:,:50],atol=1e-7)
    checks['filter_and_gru_prefix_causality']=True
    np.savez_compressed(out/'checkpoint_predictions.npz',**saved)
    np.savez_compressed(out/'checkpoint_inputs.npz',**checkpoints)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(policy_rows).to_csv(out/'cost_sensitivity.csv',index=False)
    pd.DataFrame(learning).to_csv(out/'learning_curve.csv',index=False)
    (out/'integrity.json').write_text(json.dumps(checks,indent=2))
    (out/'model_metadata.json').write_text(json.dumps(metadata,indent=2))
    (out/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
    (out/'runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-started},indent=2))
    print(f'Seed {seed}: finished in {time.perf_counter()-started:.1f}s',flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    cfg=json.loads((ROOT/'config.json').read_text())
    if args.smoke:
        cfg.update(seeds=[1],train_episodes=100,development_episodes=40,calibration_episodes=100,
                   test_episodes=80,matched_pairs=20,shared_prefix_pairs=20,neural_epochs=2,
                   learning_sizes=[1,4,100])
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(cfg['torch_threads'])
    (args.output/'config_used.json').write_text(json.dumps(cfg,indent=2))
    (args.output/'environment.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),
       'numpy':np.__version__,'torch':torch.__version__,'device':'cpu',
       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
    rows=[]
    for seed in cfg['seeds']:
        rows.extend(run_seed(seed,cfg,args.output))
        pd.DataFrame(rows).to_csv(args.output/'metrics_all_seeds.csv',index=False)
    frame=pd.DataFrame(rows)
    numeric=[c for c in frame.select_dtypes(include=np.number) if c!='seed']
    summary=frame.groupby(['split','method'])[numeric].agg(['mean','std'])
    summary.columns=[f'{a}_{b}' for a,b in summary.columns];summary.to_csv(args.output/'summary.csv')
    print('Finished',args.output/'summary.csv',flush=True)


if __name__=='__main__':main()
