"""E08/E10 pilot: equal-size aligned Teacher/Student LoRA experience transfer.

Teacher is adapted on successful development trajectories, not assumed improved.
Student alignment metrics do not establish physical success improvement.
"""
import argparse,copy,json,time
import numpy as np
from runtime import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--steps',type=int,default=16);ap.add_argument('--samples',type=int,default=12)
    ap.add_argument('--expert-dir')
    args=ap.parse_args();outdir=ROOT/'runs'/args.run;outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'run.json').exists():raise ValueError('Run id already exists')
    seed_all(20261108);policy=OpenVLARuntime();torch=policy.torch
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    cfg=LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],layers_to_transform=[28,29,30,31],lora_dropout=0.)
    policy.model.language_model=get_peft_model(policy.model.language_model,cfg,adapter_name='teacher')
    initial=copy.deepcopy(get_peft_model_state_dict(policy.model.language_model,adapter_name='teacher'))
    records=[]
    for source in args.sources.split(','):
        for rp in sorted((ROOT/'runs'/source).glob('task*/result.json')):
            result=json.loads(rp.read_text())
            if not result['valid_episode'] or not result['success'] or result['task_id']>=6:continue
            trajectory=np.load(rp.parent/'trajectory.npz')
            for op in sorted(rp.parent.glob('observation_*.npz')):
                step=int(op.stem.split('_')[-1])
                if step>80:continue
                records.append({'image':np.load(op)['image'],'tokens':trajectory['token_ids'][step],
                    'instruction':result['instruction'],'source':str(op.relative_to(ROOT)),
                    'split':'transfer_holdout' if result['initial_state_id']==2 else 'transfer_train'})
    if args.expert_dir:
        directory=ROOT/args.expert_dir;manifest=json.loads((directory/'manifest.json').read_text());records=[]
        for row in manifest['rows']:
            data=np.load(directory/row['file'])
            records.append({'image':data['image'],'tokens':data['tokens'],'instruction':row['instruction'],
                'source':str((directory/row['file']).relative_to(ROOT)),'split':row['split']})
    train=[r for r in records if r['split']=='transfer_train']
    hold=[r for r in records if r['split']=='transfer_holdout']
    rng=np.random.default_rng(20261108);rng.shuffle(train);rng.shuffle(hold)
    train=train[:args.samples];hold=hold[:max(3,args.samples//3)]
    if not train or not hold:raise ValueError('Need successful, episode-separated train and holdout')
    def forward(r,image=None):
        x=policy.inputs(r['image'] if image is None else image,r['instruction']);length=x['input_ids'].shape[1]
        ids=torch.as_tensor(r['tokens'],device=policy.device).long();prefix=ids[:-1][None]
        x['input_ids']=torch.cat([x['input_ids'],prefix],1)
        if 'attention_mask' in x:x['attention_mask']=torch.cat([x['attention_mask'],torch.ones_like(prefix)],1)
        result=policy.model(**x,use_cache=False,output_hidden_states=True,return_dict=True)
        start=length+result.logits.shape[1]-x['input_ids'].shape[1]-1
        logits=result.logits[0,start:start+7].float();hidden=result.hidden_states[-1][0,start].float()
        return logits,hidden,ids
    def parameters():return [p for p in policy.model.parameters() if p.requires_grad]
    write_json(outdir/'run.json',{'arguments':vars(args),'experiment_ids':['E08','E10'],
        'code_sha256':source_hashes(),'train_examples':[r['source'] for r in train],
        'holdout_examples':[r['source'] for r in hold],
        'trainable_parameters':sum(p.numel() for p in parameters()),
        'teacher_definition':'same base checkpoint plus LoRA adapted to '+('official human demonstrations' if args.expert_dir else 'successful frozen-policy trajectories'),
        'limits':['small transfer pilot','teacher is not assumed superior','no robot success claim from alignment alone']})
    policy.model.eval()
    def expert_nll(items):
        with torch.no_grad():return float(np.mean([float(torch.nn.functional.cross_entropy(forward(r)[0],torch.as_tensor(r['tokens'],device=policy.device))) for r in items]))
    teacher_before=expert_nll(hold)
    optimizer=torch.optim.AdamW(parameters(),lr=1e-4,weight_decay=0.)
    for step in range(args.steps):
        r=train[step%len(train)];optimizer.zero_grad(set_to_none=True)
        z,h,ids=forward(r);loss=torch.nn.functional.cross_entropy(z,ids)
        loss.backward();torch.nn.utils.clip_grad_norm_(parameters(),1.);optimizer.step()
        append_json(outdir/'teacher_updates.jsonl',{'step':step,'loss':float(loss.detach())})
    policy.model.language_model.save_pretrained(outdir/'teacher_adapter')
    write_json(outdir/'teacher_alignment.json',{'heldout_sequence_NLL_before':teacher_before,
        'heldout_sequence_NLL_after':expert_nll(hold),'scope':'imitation of input demonstration, not robot success'})
    # Cache the Teacher's new completion and internal experience at each state.
    for number,r in enumerate(train+hold):
        r['tokens']=policy.predict(r['image'],r['instruction'])['token_ids']
        with torch.no_grad():
            z,h,ids=forward(r);p=z.index_select(-1,policy.action_index).softmax(-1)
            r['teacher_prob']=p.cpu();r['teacher_hidden']=h.cpu()
        np.savez_compressed(outdir/f'experience_{number:03d}.npz',image=r['image'],tokens=r['tokens'],
            probabilities=r['teacher_prob'].numpy(),hidden=r['teacher_hidden'].numpy(),
            instruction=np.asarray(r['instruction']),source=np.asarray(r['source']),split=np.asarray(r['split']))
    def evaluate(items):
        values=[]
        with torch.no_grad():
            for r in items:
                z,h,ids=forward(r);lp=z.index_select(-1,policy.action_index).log_softmax(-1)
                p=r['teacher_prob'].to(policy.device);th=r['teacher_hidden'].to(policy.device)
                values.append([float((p*(p.clamp_min(1e-30).log()-lp)).sum(-1).mean()),
                    float((h-th).square().mean()/(th.square().mean()+1e-12)),
                    float((z.argmax(-1)==ids).float().mean())])
        return dict(zip(['teacher_conditional_KL','relative_hidden_MSE','teacher_token_agreement'],np.mean(values,axis=0)))
    summary=[]
    for mode in ['sequence','probabilities','hidden','probabilities_hidden']:
        policy.model.language_model.add_adapter(mode,cfg);policy.model.language_model.set_adapter(mode)
        set_peft_model_state_dict(policy.model.language_model,initial,adapter_name=mode)
        before=evaluate(hold);pars=parameters();optimizer=torch.optim.AdamW(pars,lr=1e-4,weight_decay=0.)
        for step in range(args.steps):
            r=train[step%len(train)];optimizer.zero_grad(set_to_none=True)
            z,h,ids=forward(r);v=z.index_select(-1,policy.action_index);lp=v.log_softmax(-1)
            p=r['teacher_prob'].to(policy.device);th=r['teacher_hidden'].to(policy.device)
            prob_loss=(p*(p.clamp_min(1e-30).log()-lp)).sum(-1).mean()
            hidden_loss=(h-th).square().mean()/(th.square().mean()+1e-12)
            loss={'sequence':torch.nn.functional.cross_entropy(z,ids),'probabilities':prob_loss,
                  'hidden':hidden_loss,'probabilities_hidden':prob_loss+hidden_loss}[mode]
            # E10 follows intermediate measurements, not just the optimized loss.
            top=torch.topk(p[0],2).indices
            metrics=[v[0,top[0]]-v[0,top[1]],-(lp[0].exp()*lp[0]).sum(),h[:32].mean()]
            oldm=[float(m.detach()) for m in metrics]
            metric_grads=[]
            if step in [0,args.steps-1]:
                for m in metrics:
                    metric_grads.append([None if g is None else g.detach().clone()
                        for g in torch.autograd.grad(m,pars,retain_graph=True,allow_unused=True)])
            loss.backward();torch.nn.utils.clip_grad_norm_(pars,1.)
            oldpars=[p.detach().clone() for p in pars] if metric_grads else []
            optimizer.step()
            update={'mode':mode,'step':step,'loss':float(loss.detach()),'metrics_before':oldm}
            if metric_grads:
                delta=[p.detach()-old for p,old in zip(pars,oldpars)]
                predicted=[float(sum((g*d).sum() for g,d in zip(gs,delta) if g is not None)) for gs in metric_grads]
                with torch.no_grad():
                    nz,nh,_=forward(r);nv=nz.index_select(-1,policy.action_index);nlp=nv.log_softmax(-1)
                    newm=[float(nv[0,top[0]]-nv[0,top[1]]),float(-(nlp[0].exp()*nlp[0]).sum()),float(nh[:32].mean())]
                update.update({'predicted_metric_delta':predicted,'actual_metric_delta':np.array(newm)-oldm,
                    'metric_names':['fixed_candidate_log_odds','first_action_entropy','hidden_first32_mean']})
            append_json(outdir/'student_updates.jsonl',update)
        after=evaluate(hold);policy.model.language_model.save_pretrained(outdir/f'student_{mode}')
        row={'mode':mode,'before':before,'after':after,'steps':args.steps,'scope':'held-out episode imitation; not physical improvement'}
        summary.append(row);write_json(outdir/'summary.json',summary);print('TRANSFER',json.dumps(jsonable(row)),flush=True)
    write_json(outdir/'status.json',{'status':'completed_pilot','experiment_ids':['E08','E10'],
        'still_pending':['physical student evaluation','response-operator experience','input-memory injection','matched byte budgets']})

if __name__=='__main__':main()
