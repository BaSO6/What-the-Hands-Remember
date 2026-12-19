"""E09: matched-compute sampling controls on a fixed logged experience pool.

Two optimization rounds do NOT constitute closed-loop self-training: no new
trajectories are generated between them. This limitation is explicit in output.
"""
import argparse,copy,json,collections
from runtime import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--steps-per-round',type=int,default=12);args=ap.parse_args()
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists():raise ValueError('Use new run id')
    policy=OpenVLARuntime();torch=policy.torch;seed_all(20261108)
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    cfg=LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],layers_to_transform=[28,29,30,31],lora_dropout=0.)
    policy.model.language_model=get_peft_model(policy.model.language_model,cfg,adapter_name='all')
    initial=copy.deepcopy(get_peft_model_state_dict(policy.model.language_model,adapter_name='all'))
    examples=[]
    for source in args.sources.split(','):
        for rp in sorted((ROOT/'runs'/source).glob('task*/result.json')):
            r=json.loads(rp.read_text())
            if not r['valid_episode'] or r['task_id']>=6:continue
            data=np.load(rp.parent/'trajectory.npz')
            for op in sorted(rp.parent.glob('observation_*.npz')):
                step=int(op.stem.split('_')[-1])
                if step not in [20,40,60]:continue
                examples.append({'image':np.load(op)['image'],'tokens':data['token_ids'][step],
                    'instruction':r['instruction'],'success':r['success'],'task':r['task_id'],
                    'initial_state':r['initial_state_id'],'source':str(op.relative_to(ROOT))})
    train=[r for r in examples if r['initial_state']!=2];evaluation=[r for r in examples if r['initial_state']==2]
    def forward(r):
        x=policy.inputs(r['image'],r['instruction']);length=x['input_ids'].shape[1]
        ids=torch.as_tensor(r['tokens'],device=policy.device).long();prefix=ids[:-1][None]
        x['input_ids']=torch.cat([x['input_ids'],prefix],1)
        if 'attention_mask' in x:x['attention_mask']=torch.cat([x['attention_mask'],torch.ones_like(prefix)],1)
        output=policy.model(**x,use_cache=False,output_hidden_states=True,return_dict=True)
        start=length+output.logits.shape[1]-x['input_ids'].shape[1]-1
        return output.logits[0,start:start+7].float(),output.hidden_states[-1][0,start].float(),ids
    with torch.no_grad():
        baseline=[]
        for r in evaluation:
            z,h,_=forward(r);baseline.append((z.index_select(-1,policy.action_index).softmax(-1).cpu(),h.cpu()))
    write_json(out/'run.json',{'experiment_ids':['E09','E10'],'arguments':vars(args),'code_sha256':source_hashes(),
        'train_examples':[r['source'] for r in train],'heldout_examples':[r['source'] for r in evaluation],
        'scope':'fixed logged data, matched update count; not online regenerated self-training'})
    for mode in ['all','success','balanced_success']:
        if mode!='all':
            policy.model.language_model.add_adapter(mode,cfg);policy.model.language_model.set_adapter(mode)
            set_peft_model_state_dict(policy.model.language_model,initial,adapter_name=mode)
        policy.model.eval();params=[p for p in policy.model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
        weights=np.array([1. if mode=='all' or r['success'] else 0. for r in train])
        if mode=='balanced_success':
            task_mass=collections.Counter()
            for r,w in zip(train,weights):task_mass[r['task']]+=w
            weights=np.array([w/max(1,task_mass[r['task']]) for r,w in zip(train,weights)])
        weights/=weights.sum();rng=np.random.default_rng(20261108)
        expected={t:float(sum(w for r,w in zip(train,weights) if r['task']==t)) for t in range(6)}
        for round_index in range(2):
            counts=collections.Counter()
            for step in range(args.steps_per_round):
                r=train[int(rng.choice(len(train),p=weights))];counts[r['task']]+=1
                opt.zero_grad(set_to_none=True);z,h,ids=forward(r);loss=torch.nn.functional.cross_entropy(z,ids)
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
            measurements=[]
            with torch.no_grad():
                for r,(basep,baseh) in zip(evaluation,baseline):
                    z,h,ids=forward(r);lp=z.index_select(-1,policy.action_index).log_softmax(-1);p=basep.to(policy.device)
                    measurements.append({'task':r['task'],'source':r['source'],'original_episode_success':r['success'],
                        'conditional_KL_from_initial':float((p*(p.clamp_min(1e-30).log()-lp)).sum(-1).mean()),
                        'relative_hidden_change':float((h-baseh.to(policy.device)).square().mean()/(baseh.square().mean()+1e-12)),
                        'old_action_NLL':float(torch.nn.functional.cross_entropy(z,ids))})
            record={'mode':mode,'round':round_index,'expected_task_weights':expected,'sampled_task_counts':dict(counts),
                'measurements':measurements,'warning':'NLL of original actions is not success; failed trajectories include bad actions'}
            append_json(out/'results.jsonl',record);print('SELECTION',mode,round_index,expected,flush=True)
        policy.model.language_model.save_pretrained(out/f'adapter_{mode}')
    write_json(out/'status.json',{'status':'completed_fixed_data_control','still_pending':['on-policy data regeneration','physical evaluation','larger seeds']})

if __name__=='__main__':main()
