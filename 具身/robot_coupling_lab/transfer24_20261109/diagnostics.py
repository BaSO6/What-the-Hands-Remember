"""Prespecified mechanistic diagnostics. Physical outcomes never enter student updates."""
from core import *
from diagnose import softmax,kl
import argparse,traceback

class Capture:
    def __init__(self,p):
        self.p=p;self.layers=[4,16,28];self.v={};self.o={};self.handles=[]
        self.mods=p.model.language_model.get_base_model().model.layers
        for l in self.layers:
            def vh(m,a,r,l=l):self.v[l]=r.detach().float().cpu().numpy()
            def oh(m,a,l=l):self.o[l]=a[0].detach().float().cpu().numpy()
            self.handles+=[self.mods[l].self_attn.v_proj.register_forward_hook(vh),self.mods[l].self_attn.o_proj.register_forward_pre_hook(oh)]
    def run(self,im,text,tokens):
        r,o,x,start=self.p.score_fixed_prefix(im,text,tokens,attention=True,return_raw=True)
        data={}
        for l in self.layers:
            a=self.mods[l].self_attn
            v=self.v[l][0].reshape(-1,a.num_key_value_heads,a.head_dim).transpose(1,0,2)
            v=np.repeat(v,a.num_heads//a.num_key_value_heads,axis=0)
            data[l]={'v':v,'a':o.attentions[l][0,:,start,:].detach().float().cpu().numpy(),'o':self.o[l][0,start]}
        del o
        return r,data,start

def mechanism(p,cap,t,arm):
    dest=OUT/'diagnostics'/arm/t['id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    ep=OUT/'eval'/'base_single'/f"{t['id']}_i020";cp=ep/'checkpoint_0020.pkl'
    if not cp.exists():cp=ep/'checkpoint_0000.pkl'
    env,obs=task_env(t,20);obs,_=restore_checkpoint(env,cp,refresh=True);im=official_image(obs)
    step=int(cp.stem.split('_')[-1]);tokens=np.load(ep/'trajectory.npz')['token_ids'][step]
    text=t['instruction'];ctext=instruction(t,'catalog')
    b=p.score_fixed_prefix(im,text,tokens,layers=LAYERS);cb=p.score_fixed_prefix(im,ctext,tokens,layers=LAYERS)
    rep=p.score_fixed_prefix(im,text,tokens);bright=p.score_fixed_prefix(np.clip(im.astype(float)*1.03,0,255).astype(np.uint8),text,tokens)
    prob=softmax(b['valid_logits']);i,j=np.argsort(prob[0])[-2:][::-1]
    movable=[]
    for name,obj in env.env.objects_dict.items():
        if obj.joints and np.asarray(env.sim.data.get_joint_qpos(obj.joints[-1])).size==7:movable.append(name)
    relevant=[n for n in env.obj_of_interest if n in movable]
    target=next((n for n in relevant if 'bowl' in n),relevant[0] if relevant else (movable[0] if movable else None))
    rows=[];np.savez_compressed(dest/'base.npz',image=im,tokens=tokens,logits=b['valid_logits'],hidden=b['hidden'],catalog_logits=cb['valid_logits'],catalog_hidden=cb['hidden'])
    base_record={'repeat_max_logit_error':float(np.max(abs(rep['valid_logits']-b['valid_logits']))),'brightness_KL':kl(prob,softmax(bright['valid_logits'])).tolist(),'catalog_KL':kl(prob,softmax(cb['valid_logits'])).tolist(),'target':target,'target_is_interest':target in relevant,'candidate_indices':[int(i),int(j)]}
    if target:
        for axis in [0,1]:
            for eps in [.002,.005]:
                ss=[];cs=[];ims=[]
                for sign in [-1,1]:
                    restore_checkpoint(env,cp);ob=perturb_object(env,target,axis,sign*eps);image=official_image(ob);ims.append(image)
                    ss.append(p.score_fixed_prefix(image,text,tokens,layers=LAYERS));cs.append(p.score_fixed_prefix(image,ctext,tokens))
                dz=(ss[1]['valid_logits'].astype(float)-ss[0]['valid_logits'])/(2*eps)
                cdz=(cs[1]['valid_logits'].astype(float)-cs[0]['valid_logits'])/(2*eps)
                fisher=(prob*dz**2).sum(-1)-(prob*dz).sum(-1)**2
                row={'axis':axis,'offset_m':eps,'physical_logodds_response':float(dz[0,i]-dz[0,j]),'catalog_physics_interaction':float((cdz[0,i]-cdz[0,j])-(dz[0,i]-dz[0,j])),
                    'exact_conditional_KL':kl(prob,softmax(ss[1]['valid_logits'])).tolist(),'fisher_KL':(.5*eps**2*fisher).tolist(),'hidden_response_norm':np.linalg.norm((ss[1]['hidden']-ss[0]['hidden'])/(2*eps),axis=-1).tolist()}
                np.savez_compressed(dest/f'axis{axis}_eps{eps}.npz',minus_logits=ss[0]['valid_logits'],plus_logits=ss[1]['valid_logits'],minus_hidden=ss[0]['hidden'],plus_hidden=ss[1]['hidden'],catalog_minus_logits=cs[0]['valid_logits'],catalog_plus_logits=cs[1]['valid_logits'])
                if axis==0 and eps==.005:
                    br,bd,start=cap.run(im,text,tokens);cr,cd,_=cap.run(ims[1],text,tokens);decomp=[]
                    for l in cap.layers:
                        x,y=bd[l],cd[l];dv=y['v']-x['v'];da=y['a']-x['a']
                        c=np.einsum('hk,hkd->hd',x['a'],dv);r=np.einsum('hk,hkd->hd',da,x['v']);cross=np.einsum('hk,hkd->hd',da,dv)
                        total=c+r+cross;observed=(y['o']-x['o']).reshape(c.shape)
                        dr={'layer':l,'content_norm':float(np.linalg.norm(c)),'route_norm':float(np.linalg.norm(r)),'cross_norm':float(np.linalg.norm(cross)),'reconstruction_error':float(np.linalg.norm(total-observed)),'effects':{}}
                        for key,value in [('sham',np.zeros_like(c)),('content',c),('route',r),('cross',cross),('sum',total)]:
                            patchvalue=torch.tensor(x['o']+value.reshape(-1),device=p.device,dtype=p.dtype)
                            def patch(module,args):
                                v=args[0].clone();v[0,start]=patchvalue;return (v,)+args[1:]
                            hook=cap.mods[l].self_attn.o_proj.register_forward_pre_hook(patch)
                            try:changed=p.score_fixed_prefix(im,text,tokens,attention=True)
                            finally:hook.remove()
                            delta=changed['valid_logits']-br['valid_logits']
                            dr['effects'][key]={'logodds_delta':float(delta[0,i]-delta[0,j]),'conditional_KL':kl(softmax(br['valid_logits']),softmax(changed['valid_logits'])).tolist()}
                        decomp.append(dr)
                        np.savez_compressed(dest/f'attention_layer{l}.npz',base_weights=x['a'],perturbed_weights=y['a'],content=c,route=r,cross=cross)
                    row['attention']=decomp
                rows.append(row)
    env.close();write_json(dest/'complete.json',{'arm':arm,'task':t,'controls':base_record,'perturbations':rows,'scope':'controlled sensitivity and path effects, not causal success claim'})
    print('DIAG_COMPLETE',arm,t['id'],flush=True)

def branches(p,t):
    dest=OUT/'branches'/t['id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    ep=OUT/'eval'/'base_single'/f"{t['id']}_i020";cp=ep/'checkpoint_0040.pkl'
    if not cp.exists():cp=ep/'checkpoint_0000.pkl'
    startstep=int(cp.stem.split('_')[-1]);env,obs=task_env(t,20);obs,_=restore_checkpoint(env,cp);im=official_image(obs)
    base=p.batch_predict([im],[t['instruction']])[0];tokens=base['token_ids'].copy()
    cand=[tokens.copy(),tokens.copy(),tokens.copy()]
    ranked=np.argsort(base['valid_logits'][0]);cand[1][0]=p.action_ids[ranked[-2]]
    # Opposite end of action bins corresponds to opposite decoded gripper command.
    cand[2][-1]=p.action_ids[0] if p.decode(tokens)[1][-1]>0 else p.action_ids[-1]
    logps=[]
    for ts in cand:
        z,_,ix=p.fixed(im,t['instruction'],ts,hidden=False);logps.append(float(z.log_softmax(-1)[torch.arange(7,device=p.device),ix].sum()))
    env.close();active=[];outcomes=[];initial_ctrl=[];initial_q=[]
    for n,ts in enumerate(cand):
        e,o=task_env(t,20);o,_=restore_checkpoint(e,cp);raw,sent=p.decode(ts);o,r,done,info=e.step(sent.tolist());ph=physical_observation(e,o)
        initial_ctrl.append(ph['actuator_ctrl']);initial_q.append(ph['qpos'])
        active.append({'id':n,'env':e,'obs':o,'success':bool(done),'steps':1,'sent':sent,'raw':raw})
    for step in range(CONF['max_steps']-startstep-1):
        if not active:break
        preds=p.batch_predict([official_image(x['obs']) for x in active],[t['instruction']]*len(active));nxt=[]
        for a,pr in zip(active,preds):
            if not a['success']:
                a['obs'],_,done,_=a['env'].step(pr['sent_action'].tolist());a['success']=bool(done);a['steps']+=1
            if a['success'] or step==CONF['max_steps']-startstep-2:
                outcomes.append({'candidate':a['id'],'success':a['success'],'steps':a['steps'],'sent_action':a['sent'].tolist(),'raw_action':a['raw'].tolist()});a['env'].close()
            else:nxt.append(a)
        active=nxt
    outcomes.sort(key=lambda x:x['candidate']);weights=softmax(np.asarray(logps));risk=1-np.array([x['success'] for x in outcomes],float);R=float(weights@risk)
    q=softmax(np.log(weights+1e-300)-5*risk)
    rec={'task':t,'checkpoint_step':startstep,'candidates':outcomes,'candidate_log_probabilities':logps,'candidate_renormalized_probabilities':weights.tolist(),'sampled_failure_labels':risk.tolist(),'expected_risk_within_candidates':R,'risk_logit_gradient':(weights*(risk-R)).tolist(),'oracle_reweighted_risk':float(q@risk),'first_step_control_pair_distances':[[float(np.linalg.norm(x-y)) for y in initial_ctrl] for x in initial_ctrl],'first_step_state_pair_distances':[[float(np.linalg.norm(x-y)) for y in initial_q] for x in initial_q],'warning':'three fixed branches; single binary samples, no calibrated population risk; oracle uses future labels'}
    write_json(dest/'complete.json',rec);print('BRANCH_COMPLETE',t['id'],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args()
    while not all((OUT/'models'/arm['id']/'complete.json').exists() for arm in CONF['arms']):time.sleep(10)
    seed_all(CONF['seed']);p=Policy(attention='eager');cap=Capture(p)
    tasks=[t for t in CONF['tasks'] if t['id'] in CONF['diagnostic_tasks']]
    arms=['base']+[x['id'] for x in CONF['arms']]
    for idx,arm in enumerate(arms):
        if idx%2!=a.worker:continue
        if arm=='base':p.reset()
        else:p.load(OUT/'models'/arm/'weights.pt')
        for t in tasks:mechanism(p,cap,t,arm)
    p.reset()
    # Branch simulations are split between workers, fixed base continuation policy.
    for idx,t in enumerate(tasks):
        if idx%2==a.worker:branches(p,t)
    write_json(OUT/f'diagnostics{a.worker}_complete.json',{'status':'completed'})
if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);(OUT/f'failure_diag_{os.environ.get("CUDA_VISIBLE_DEVICES","unknown")}.txt').write_text(traceback.format_exc());raise
