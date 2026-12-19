from core import *
import argparse,traceback

def collect(p):
    t=CONF['tasks'][0];d=OUT/'source'
    for k in range(0,len(CONF['train_initial_states']),4):
        run_episodes(p,[(t,i) for i in CONF['train_initial_states'][k:k+4]],d,sample=True,keep_images=True)
    rows=[json.loads(x.read_text()) for x in sorted(d.glob('T*/result.json'))]
    write_json(d/'complete.json',{'episodes':len(rows),'successes':sum(x['success'] for x in rows),'only_task':'T01','data_scope':'new frozen-agent stochastic rollouts only'})

def dataset():
    eps=[]
    for f in sorted((OUT/'source').glob('T*/result.json')):
        rr=json.loads(f.read_text());eps.append((f.parent,rr))
    mean=np.mean([x['success'] for _,x in eps]);items=[]
    for ep,rr in eps:
        data=np.load(ep/'trajectory.npz');n=len(data['token_ids']);rew=float(rr['success'])
        # Equal episode weight: eight uniformly spaced distinct states per episode.
        for step in np.linspace(0,n-1,min(n,8),dtype=int):
            items.append({'image':data['images'][step],'tokens':data['token_ids'][step],
                'behavior_logp':data['chosen_log_probabilities'][step].sum(),
                'behavior_probs':data['valid_probabilities'][step],
                'reward':rew,'advantage':rew-(len(eps)*mean-rew)/max(1,len(eps)-1),
                'episode':ep.name,'step':int(step)})
    return items

def anchors():
    rows=[]
    for t in CONF['tasks']:
        ep=OUT/'eval'/'base_single'/f"{t['id']}_i020"
        f=ep/'observation_0020.npz'
        if not f.exists():f=ep/'observation_0000.npz'
        d=np.load(f);rows.append((t,d['image'],d['tokens']))
    return rows

def metric(p,r,text):
    z,h,ids=p.fixed(r['image'],text,r['tokens'],grad=True)
    lp=z.log_softmax(-1);ix=torch.topk(z[0].detach(),2).indices
    return z,h,ids,ix,[z[0,ix[0]]-z[0,ix[1]],-(lp[0].exp()*lp[0]).sum(),h[-1].square().mean()]

def train(p,arm,data):
    dest=OUT/'models'/arm['id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    p.reset(arm['locus']);pars=p.params();initial=[x.detach().clone() for x in pars]
    text=instruction(CONF['tasks'][0],arm['prompt'])
    rows=data # Same physical samples; SFT objective intentionally imitates all outcomes.
    rng=np.random.default_rng(CONF['seed']);order=rng.permutation(len(rows))
    # Reference is evaluated in the student's prompt; actual behavior density is preserved separately.
    refs=[]
    with torch.no_grad():
        for r in rows:
            z,_,ids=p.fixed(r['image'],text,r['tokens'],hidden=False)
            refs.append(z.log_softmax(-1).cpu())
    target_before=[];target_grads=[]
    for t,im,tokens in anchors():
        z,h,ids=p.fixed(im,t['instruction'],tokens,True);nll=torch.nn.functional.cross_entropy(z,ids)
        gs=torch.autograd.grad(nll,pars,allow_unused=True)
        target_grads.append([None if g is None else g.detach().cpu() for g in gs])
        target_before.append({'task':t['id'],'nll':float(nll.detach()),'logits':z.detach().cpu().numpy(),'hidden':h.detach().cpu().numpy()})
        del z,h,nll,gs
    opt=torch.optim.AdamW(pars,lr=CONF['lr'],weight_decay=0.)
    for step in range(CONF['training_steps']):
        opt.zero_grad(set_to_none=True);losses=[];ratios=[];clips=[];gnorm=0.
        chosen=[int(order[(step*CONF['batch_size']+k)%len(rows)]) for k in range(CONF['batch_size'])]
        for ri in chosen:
            r=rows[ri];z,h,ids=p.fixed(r['image'],text,r['tokens'],True,hidden=False);lp=z.log_softmax(-1)
            selected=lp[torch.arange(7,device=p.device),ids];ref=refs[ri].to(p.device)
            reg=(ref.exp()*(ref-lp)).sum(-1).mean()
            if arm['objective']=='sft':loss=-selected.mean()+CONF['kl_weight']*reg
            else:
                # Offline clipped importance-weighted policy-gradient surrogate.
                # State occupancy is from fixed source agent, not on-policy PPO.
                logratio=(selected.sum()-float(r['behavior_logp'])).clamp(-20,20)
                ratio=logratio.exp();adv=float(r['advantage'])
                clipped=ratio.clamp(1-CONF['ppo_clip'],1+CONF['ppo_clip'])
                loss=-torch.minimum(ratio*adv,clipped*adv)+CONF['kl_weight']*reg
                ratios.append(float(ratio.detach()));clips.append(float(abs(float(ratio.detach())-1)>CONF['ppo_clip']))
            (loss/len(chosen)).backward();losses.append(float(loss.detach()))
            del z,h,lp,loss
        gnorm=float(torch.nn.utils.clip_grad_norm_(pars,CONF['gradient_clip']))
        # Measure three different intermediates through the *actual* optimizer update.
        probe=rows[chosen[0]];traced=step in [0,31,CONF['training_steps']-1]
        if traced:
            z,h,ids,ix,ms=metric(p,probe,text)
            mg=[[None if g is None else g.detach().clone() for g in torch.autograd.grad(m,pars,retain_graph=True,allow_unused=True)] if m.requires_grad else [None for _ in pars] for m in ms]
            oldm=[float(m.detach()) for m in ms];old=[x.detach().clone() for x in pars]
            del z,h,ms
        opt.step()
        rr={'step':step,'loss':float(np.mean(losses)),'gradient_norm_preclip':gnorm,'ratio_mean':float(np.mean(ratios)) if ratios else None,'clip_fraction':float(np.mean(clips)) if clips else None}
        if traced:
            delta=[x.detach()-y for x,y in zip(pars,old)]
            pred=[float(sum((g*d).sum() for g,d in zip(gs,delta) if g is not None)) for gs in mg]
            with torch.no_grad():
                z,h,ids=p.fixed(probe['image'],text,probe['tokens']);lp=z.log_softmax(-1)
                new=[float(z[0,ix[0]]-z[0,ix[1]]),float(-(lp[0].exp()*lp[0]).sum()),float(h[-1].square().mean())]
            rr.update({'metric_names':['fixed_pair_log_odds','entropy','last_hidden_mean_square'],'before':oldm,'predicted_delta':pred,'actual_delta':(np.array(new)-oldm).tolist(),'delta_norm':float(sum(d.square().sum() for d in delta).sqrt())})
            del delta,old,mg
        append_json(dest/'updates.jsonl',rr)
        if step%8==0:print('TRAIN',arm['id'],step,rr['loss'],flush=True)
    delta=[x.detach().cpu()-y.cpu() for x,y in zip(pars,initial)]
    comparisons=[]
    for (t,im,tokens),old,gs in zip(anchors(),target_before,target_grads):
        z,h,ids=p.fixed(im,t['instruction'],tokens);nll=float(torch.nn.functional.cross_entropy(z,ids))
        pred=float(sum((g*d).sum() for g,d in zip(gs,delta) if g is not None))
        oldz=torch.tensor(old['logits']);oldp=oldz.softmax(-1);kl=float((oldp*(oldp.log()-z.cpu().log_softmax(-1))).sum(-1).mean())
        comparisons.append({'task':t['id'],'surrogate':'baseline action NLL; no expert correctness assumed','predicted_nll_delta':pred,'actual_nll_delta':nll-old['nll'],'conditional_KL':kl,'hidden_delta_per_layer':np.linalg.norm(h.cpu().numpy()-old['hidden'],axis=-1).tolist()})
    write_json(dest/'cross_task_update.json',comparisons);p.save(dest/'weights.pt')
    write_json(dest/'complete.json',{'arm':arm,'trainable_parameters':sum(x.numel() for x in pars),'model_parameters':sum(x.numel() for x in p.model.parameters())+sum(x.numel() for x in p.residual.parameters()),'source_states':len(rows),'success_states':sum(r['reward'] for r in rows),'update_norm':float(sum(d.square().sum() for d in delta).sqrt()),'rl_definition':'offline clipped action-importance policy gradient with terminal reward, fixed source occupancy; not on-policy PPO','sft_definition':'all generated source actions, successes and failures, equally weighted per episode','no_target_training':True})
    print('TRAIN_COMPLETE',arm['id'],flush=True)

def evaluate(p,name,states,prompt='single'):
    d=OUT/'eval'/name
    jobs=[(t,i) for t in CONF['tasks'] for i in states]
    for k in range(0,len(jobs),4):run_episodes(p,jobs[k:k+4],d,prompt=prompt)
    write_json(d/'complete.json',{'episodes':len(list(d.glob('T*/result.json'))),'prompt':prompt,'initial_states':states})

def wait_file(path):
    while not path.exists():time.sleep(10)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args()
    OUT.mkdir(exist_ok=True);seed_all(CONF['seed']);p=Policy()
    write_json(OUT/f'worker{a.worker}_status.json',{'status':'started','unix':time.time()})
    if a.worker==0:collect(p)
    else:
        evaluate(p,'base_single',[20]);write_json(OUT/'baseline_anchors_ready.json',{'ready':True})
    wait_file(OUT/'source'/'complete.json');wait_file(OUT/'baseline_anchors_ready.json')
    data=dataset();locus='head' if a.worker==0 else 'llm'
    arms=[x for x in CONF['arms'] if x['locus']==locus]
    for arm in arms:
        train(p,arm,data);p.load(OUT/'models'/arm['id']/'weights.pt');evaluate(p,arm['id']+'_single',[20])
    if a.worker==1:
        p.reset();evaluate(p,'base_catalog',[20],prompt='catalog')
    # Fixed second stage independent of observed direction: two additional paired initial states.
    for arm in arms:
        p.load(OUT/'models'/arm['id']/'weights.pt');evaluate(p,arm['id']+'_single',[21,22])
    if a.worker==0:
        p.reset();evaluate(p,'base_single',[21,22])
    # Evaluate catalog-trained models under their matching context as a secondary endpoint.
    for arm in arms:
        if arm['prompt']=='catalog':
            p.load(OUT/'models'/arm['id']/'weights.pt');evaluate(p,arm['id']+'_catalog',[20],prompt='catalog')
    write_json(OUT/f'worker{a.worker}_status.json',{'status':'completed','unix':time.time()})

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);(OUT/f'failure_{os.environ.get("CUDA_VISIBLE_DEVICES","unknown")}.txt').write_text(traceback.format_exc());raise
