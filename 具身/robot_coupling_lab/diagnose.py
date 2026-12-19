"""E01/E02/E04: paired physical intervention and fixed-prefix diagnostics.

All scores describe model sensitivity, not evidence that an intervention is safe.
"""
import argparse,json,time
import numpy as np
from runtime import *

def softmax(z):
    z=np.asarray(z,dtype=np.float64);z=z-z.max(-1,keepdims=True)
    e=np.exp(z);return e/e.sum(-1,keepdims=True)

def kl(p,q):
    return np.sum(p*(np.log(np.maximum(p,1e-300))-np.log(np.maximum(q,1e-300))),axis=-1)

class AttentionCapture:
    def __init__(self,policy,layers):
        self.layers=layers;self.policy=policy;self.values={};self.outputs={};self.handles=[]
        for layer in layers:
            att=policy.model.language_model.model.layers[layer].self_attn
            self.handles.append(att.v_proj.register_forward_hook(self.value_hook(layer)))
            self.handles.append(att.o_proj.register_forward_pre_hook(self.output_hook(layer)))
    def value_hook(self,layer):
        def hook(module,args,result):self.values[layer]=result.detach().float().cpu().numpy()
        return hook
    def output_hook(self,layer):
        def hook(module,args):self.outputs[layer]=args[0].detach().float().cpu().numpy()
        return hook
    def run(self,image,instruction,tokens):
        # Eager attention is used only in this diagnostic pass; no gradient needed.
        result,out,_,start=self.policy.score_fixed_prefix(image,instruction,tokens,attention=True,return_raw=True)
        values={};outputs={};weights={}
        for layer in self.layers:
            att=self.policy.model.language_model.model.layers[layer].self_attn
            v=self.values[layer][0].reshape(-1,att.num_key_value_heads,att.head_dim).transpose(1,0,2)
            v=np.repeat(v,att.num_heads//att.num_key_value_heads,axis=0)
            values[layer]=v;outputs[layer]=self.outputs[layer][0,start]
            weights[layer]=out.attentions[layer][0,:,start,:].detach().float().cpu().numpy()
        del out
        return result,values,outputs,weights

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',required=True)
    ap.add_argument('--run',required=True);ap.add_argument('--limit',type=int,default=6)
    ap.add_argument('--attention',action='store_true');ap.add_argument('--precision',default='bfloat16',choices=['bfloat16','float32'])
    ap.add_argument('--offsets',default='0.002,0.005');ap.add_argument('--checkpoint');ap.add_argument('--patch-paths',action='store_true');args=ap.parse_args()
    outdir=ROOT/'runs'/args.run;outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'results.jsonl').exists():raise ValueError('Use a new run id; retain old results.')
    write_json(outdir/'run.json',{'arguments':vars(args),'code_sha256':source_hashes(),
        'experiment_ids':['E01','E04']+(['E02'] if args.attention else []),'scope':'training checkpoints only'})
    policy=OpenVLARuntime(attention='eager' if args.attention else 'sdpa',precision=args.precision)
    print('ATTENTION_CLASS',type(policy.model.language_model.model.layers[0].self_attn).__name__,flush=True)
    layers=[4,16,28];capture=AttentionCapture(policy,layers) if args.attention else None
    paths=sorted(p for p in (ROOT/'runs'/args.source_run).glob('task*/checkpoint_*.pkl')
                 if (p.parent/'trajectory.npz').exists() and (p.parent/'result.json').exists())
    # Spread samples over early and later states, instead of only the initial state.
    paths=[paths[i] for i in np.linspace(0,len(paths)-1,min(args.limit,len(paths)),dtype=int)] if paths else []
    if args.checkpoint:paths=[ROOT/args.checkpoint]
    if not paths:raise ValueError('No physical checkpoints')
    for ci,path in enumerate(paths):
        meta=pickle.loads(path.read_bytes())['meta']
        if meta['task_id']>=6:raise ValueError('Diagnostic discovery uses train tasks only')
        env,task,states=create_env(meta['task_id']);env.reset();env.set_init_state(states[meta['initial_state_id']])
        obs,_=restore_checkpoint(env,path,refresh=True);image=official_image(obs)
        traj=np.load(path.parent/'trajectory.npz');tokens=traj['token_ids'][meta['step']]
        movable=[]
        for name,obj in env.env.objects_dict.items():
            if obj.joints and np.asarray(env.sim.data.get_joint_qpos(obj.joints[-1])).size==7:movable.append(name)
        if not movable:raise ValueError('No movable object')
        relevant=[n for n in env.obj_of_interest if n in movable]
        target=next((n for n in relevant if 'bowl' in n),relevant[0] if relevant else movable[0])
        alternate=task.language.replace('left','right') if 'left' in task.language else task.language.replace('right','left')
        if alternate==task.language:alternate='move the '+target.replace('_',' ')+' away from the plate'
        base=policy.score_fixed_prefix(image,task.language,tokens,layers=[0,4,8,16,24,32])
        taskbase=policy.score_fixed_prefix(image,alternate,tokens)
        repeated=policy.score_fixed_prefix(image,task.language,tokens)
        bright=policy.score_fixed_prefix(np.clip(image.astype(float)*1.03,0,255).astype(np.uint8),task.language,tokens)
        p=softmax(base['valid_logits']);order=np.argsort(p[0]);i,j=int(order[-1]),int(order[-2])
        arrays={'base_logits':base['valid_logits'],'base_hidden':base['hidden'],'tokens':tokens,'image':image,
            'alternate_task_logits':taskbase['valid_logits']}
        for eps in [float(x) for x in args.offsets.split(',')]:
            scores=[];other=[];images=[]
            for sign in [-1,1]:
                restore_checkpoint(env,path);ob=perturb_object(env,target,0,sign*eps);im=official_image(ob);images.append(im)
                scores.append(policy.score_fixed_prefix(im,task.language,tokens,layers=[0,4,8,16,24,32]))
                other.append(policy.score_fixed_prefix(im,alternate,tokens))
            minus,plus=scores;dz=(plus['valid_logits'].astype(float)-minus['valid_logits'])/(2*eps)
            variance=np.sum(p*dz**2,axis=-1)-np.sum(p*dz,axis=-1)**2
            exact=kl(p,softmax(plus['valid_logits']));approx=.5*eps**2*variance
            effect=float(dz[0,i]-dz[0,j]);otherdz=(other[1]['valid_logits'].astype(float)-other[0]['valid_logits'])/(2*eps)
            record={'checkpoint':str(path.relative_to(ROOT)),'object':target,'axis':0,'offset_m':eps,
                'instruction':task.language,'alternate_instruction':alternate,'candidate_indices':[i,j],
                'log_odds_derivative_per_m':effect,'task_physics_interaction_per_m':float(otherdz[0,i]-otherdz[0,j]-effect),
                'exact_conditional_KL':exact,'local_fisher_KL':approx,
                'repeat_forward_max_logit_error':float(np.max(np.abs(repeated['valid_logits']-base['valid_logits']))),
                'brightness_conditional_KL':kl(p,softmax(bright['valid_logits'])),
                'task_only_conditional_KL':kl(p,softmax(taskbase['valid_logits'])),
                'hidden_response_norm_per_m':np.linalg.norm((plus['hidden']-minus['hidden'])/(2*eps),axis=-1),
                'note':'7 fixed-prefix conditional distributions; not full joint KL or failure prediction'}
            arrays[f'plus_{eps}_logits']=plus['valid_logits'];arrays[f'minus_{eps}_logits']=minus['valid_logits']
            if capture and eps==.005:
                b,bv,bo,ba=capture.run(image,task.language,tokens)
                c,cv,co,ca=capture.run(images[1],task.language,tokens)
                decomposed=[]
                for layer in layers:
                    a0,a1=ba[layer],ca[layer];v0,v1=bv[layer],cv[layer]
                    content=np.einsum('hk,hkd->hd',a0,v1-v0)
                    route=np.einsum('hk,hkd->hd',a1-a0,v0)
                    cross=np.einsum('hk,hkd->hd',a1-a0,v1-v0)
                    measured=(co[layer]-bo[layer]).reshape(content.shape)
                    reconstruction=content+route+cross
                    decomposed.append({'layer':layer,'content_norm':float(np.linalg.norm(content)),
                        'routing_norm':float(np.linalg.norm(route)),'cross_norm':float(np.linalg.norm(cross)),
                        'measured_norm':float(np.linalg.norm(measured)),
                        'reconstruction_absolute_error':float(np.linalg.norm(reconstruction-measured)),
                        'precision':args.precision,'note':'finite-difference identity before output projection; numerical rounding remains'})
                    arrays[f'layer{layer}_base_attention']=a0;arrays[f'layer{layer}_perturbed_attention']=a1
                    arrays[f'layer{layer}_content']=content;arrays[f'layer{layer}_routing']=route;arrays[f'layer{layer}_cross']=cross
                    if args.patch_paths:
                        start=b['prefix_length']+b['image_tokens']-1;effects={}
                        for part,component in [('sham',np.zeros_like(content)),('content',content),('routing',route),('cross',cross),('sum',reconstruction)]:
                            value=policy.torch.tensor(bo[layer]+component.reshape(-1),device=policy.device,dtype=policy.dtype)
                            def patch(module,arguments):
                                modified=arguments[0].clone();modified[0,start]=value
                                return (modified,)+arguments[1:]
                            handle=policy.model.language_model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(patch)
                            try:
                                changed=policy.score_fixed_prefix(image,task.language,tokens,attention=True)
                            finally:handle.remove()
                            difference=changed['valid_logits']-b['valid_logits']
                            effects[part]={'fixed_pair_log_odds_change':float(difference[0,i]-difference[0,j]),
                                'conditional_KL':kl(softmax(b['valid_logits']),softmax(changed['valid_logits']))}
                        decomposed[-1]['downstream_path_interventions']=effects
                record['attention_decomposition']=decomposed
            append_json(outdir/'results.jsonl',record);print(json.dumps(jsonable(record)),flush=True)
        np.savez_compressed(outdir/f'checkpoint_{ci:03d}.npz',**arrays)
        env.close()
    write_json(outdir/'status.json',{'status':'completed_analysis','checkpoints':len(paths),
        'limitations':['finite perturbations','quantized image and bf16 forward','no downstream outcome claim']})

if __name__=='__main__':main()
