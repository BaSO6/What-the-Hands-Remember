"""Matched-model single-source transfer experiment; no target outcomes enter training."""
import sys, os, json, time, copy, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from runtime import *
import torch
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict

CONF=json.loads((HERE/'config.json').read_text())
OUT=HERE/'results'
LAYERS=[0,4,8,16,24,32]

def instruction(task,mode):
    if mode=='single':return task['instruction']
    if mode=='catalog':
        catalog='; '.join(f"{t['id']}: {t['instruction']}" for t in CONF['tasks'])
        return f"consider this task catalog: {catalog}. For this episode, execute ONLY {task['id']}: {task['instruction']}. The other tasks are context only; do not execute them"
    if mode=='length_control':
        text='; '.join([task['instruction']]*24)
        return f"consider these descriptions: {text}. For this episode, execute ONLY: {task['instruction']}"
    raise ValueError(mode)

class Policy(OpenVLARuntime):
    def __init__(self,attention='sdpa'):
        super().__init__(attention=attention,precision='float32')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cfg=LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],layers_to_transform=[28,29,30,31],lora_dropout=0.)
        self.model.language_model=get_peft_model(self.model.language_model,cfg)
        self.lora_initial=copy.deepcopy(get_peft_model_state_dict(self.model.language_model))
        class Residual(torch.nn.Module):
            def __init__(self):
                super().__init__();self.down=torch.nn.Linear(4096,128,bias=False);self.up=torch.nn.Linear(128,256,bias=False)
                torch.nn.init.zeros_(self.up.weight)
            def forward(self,h):return self.up(self.down(h.float()))
        self.residual=Residual().to(self.device)
        self.head_initial=copy.deepcopy(self.residual.state_dict())
        self.handle=self.model.language_model.get_output_embeddings().register_forward_hook(self.head_hook)
        self.mode='base';self.reset()
    def head_hook(self,module,args,result):
        if self.mode=='base':return result
        z=result.float().clone();z[...,self.action_index]+=self.residual(args[0]);return z
    def reset(self,locus=None):
        set_peft_model_state_dict(self.model.language_model,self.lora_initial)
        self.residual.load_state_dict(self.head_initial)
        self.model.requires_grad_(False);self.residual.requires_grad_(False)
        if locus=='llm':
            for n,p in self.model.language_model.named_parameters():
                if 'lora_' in n:p.requires_grad_(True)
        elif locus=='head':self.residual.requires_grad_(True)
        self.mode='base' if locus is None else locus
        self.model.eval();self.residual.eval()
    def params(self):
        return [p for p in list(self.model.parameters())+list(self.residual.parameters()) if p.requires_grad]
    def save(self,path):
        torch.save({'lora':get_peft_model_state_dict(self.model.language_model),'head':self.residual.state_dict(),'mode':self.mode},path)
    def load(self,path):
        obj=torch.load(path,map_location=self.device);self.reset(obj['mode'])
        set_peft_model_state_dict(self.model.language_model,obj['lora']);self.residual.load_state_dict(obj['head'])
        self.model.requires_grad_(False);self.residual.requires_grad_(False)
    def fixed(self,image,text,tokens,grad=False,hidden=True):
        x=self.inputs(image,text);l=x['input_ids'].shape[1]
        ids=torch.as_tensor(tokens,device=self.device).long();prefix=ids[:-1][None]
        x['input_ids']=torch.cat([x['input_ids'],prefix],1)
        x['attention_mask']=torch.cat([x['attention_mask'],torch.ones_like(prefix)],1)
        with torch.set_grad_enabled(grad):
            o=self.model(**x,use_cache=False,output_hidden_states=hidden,return_dict=True)
            start=l+o.logits.shape[1]-x['input_ids'].shape[1]-1
            logits=o.logits[0,start:start+7].float();valid=logits.index_select(-1,self.action_index)
            h=torch.stack([o.hidden_states[i][0,start].float() for i in LAYERS]) if hidden else None
        return valid,h,ids-self.action_index[0]
    def batch_predict(self,images,texts,sample=False,generators=None,features=False):
        """Direct LM cached decode, explicit padding/positions; parity checked against official path."""
        xs=[self.inputs(im,txt) for im,txt in zip(images,texts)]
        b=len(xs);maxtext=max(x['input_ids'].shape[1] for x in xs)
        with torch.no_grad():
            pixels=torch.cat([x['pixel_values'] for x in xs]);vis=self.model.projector(self.model.vision_backbone(pixels))
            nv=vis.shape[1];length=maxtext+nv
            embeds=torch.zeros(b,length,vis.shape[-1],device=self.device,dtype=self.dtype)
            mask=torch.zeros(b,length,device=self.device,dtype=torch.long)
            for i,x in enumerate(xs):
                e=self.model.get_input_embeddings()(x['input_ids'])[0]
                e=torch.cat([e[:1],vis[i],e[1:]],0);embeds[i,-len(e):]=e;mask[i,-len(e):]=1
            pos=(mask.cumsum(-1)-1).clamp_min(0)
            o=self.model.language_model(inputs_embeds=embeds,attention_mask=mask,position_ids=pos,use_cache=True,output_hidden_states=features,return_dict=True)
            hs=torch.stack([o.hidden_states[i][:,-1].float() for i in LAYERS],1).cpu().numpy() if features else None
            toks=[];zs=[];fullm=[]
            for k in range(7):
                z=o.logits[:,-1].float();v=z.index_select(-1,self.action_index);p=v.softmax(-1)
                if sample:
                    ix=torch.stack([torch.multinomial(p[i],1,generator=generators[i])[0] for i in range(b)])
                else:ix=v.argmax(-1)
                tok=self.action_index[ix];toks.append(tok);zs.append(v);fullm.append((v.logsumexp(-1)-z.logsumexp(-1)).exp())
                if k<6:
                    past=o.past_key_values;mask=torch.cat([mask,torch.ones(b,1,device=self.device,dtype=mask.dtype)],1)
                    nextpos=mask.sum(-1,keepdim=True)-1
                    o=self.model.language_model(input_ids=tok[:,None],attention_mask=mask,position_ids=nextpos,past_key_values=past,use_cache=True,return_dict=True)
            tokens=torch.stack(toks,1).cpu().numpy();logits=torch.stack(zs,1).cpu().numpy();mass=torch.stack(fullm,1).cpu().numpy()
        result=[]
        for i in range(b):
            raw,sent=self.decode(tokens[i]);v=logits[i].astype(np.float64);v-=v.max(-1,keepdims=True);p=np.exp(v);p/=p.sum(-1,keepdims=True)
            top=np.sort(logits[i],axis=-1)
            result.append({'token_ids':tokens[i],'valid_logits':logits[i],'valid_probabilities':p.astype(np.float32),
                'valid_probability_mass':mass[i],'chosen_log_probabilities':np.log(np.maximum(p[np.arange(7),tokens[i]-self.action_ids[0]],1e-30)),
                'entropy':-(p*np.log(np.maximum(p,1e-30))).sum(-1),'margin':top[:,-1]-top[:,-2],
                'raw_action':raw,'sent_action':sent,**({'hidden':hs[i]} if features else {})})
        return result

def task_env(t,init):
    env,task,states=create_env(t['task_id'],suite=t['suite'],seed=CONF['seed']+init)
    assert task.language==t['instruction'],(task.language,t)
    env.reset();obs=env.set_init_state(states[init])
    for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    return env,obs

def run_episodes(policy,jobs,directory,prompt='single',sample=False,keep_images=False):
    """One deterministic RNG per episode; simulator checkpoint/state logged at fixed times."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    active=[];result=[]
    for task,init in jobs:
        ep=directory/f"{task['id']}_i{init:03d}";ep.mkdir(exist_ok=True)
        if (ep/'result.json').exists():
            result.append(json.loads((ep/'result.json').read_text()));continue
        env,obs=task_env(task,init);seed=CONF['seed']+int(task['id'][1:])*1000+init
        g=torch.Generator(device=policy.device);g.manual_seed(seed)
        active.append(dict(task=task,init=init,env=env,obs=obs,ep=ep,g=g,rows=[],images=[],features=[],fsteps=[],start=time.time()))
    for step in range(CONF['max_steps']):
        if not active:break
        images=[official_image(a['obs']) for a in active]
        pred=policy.batch_predict(images,[instruction(a['task'],prompt) for a in active],sample,[a['g'] for a in active],features=step%20==0)
        nxt=[]
        for a,im,p in zip(active,images,pred):
            before=physical_observation(a['env'],a['obs'])
            if step in CONF['checkpoints']:
                meta={'task':a['task'],'init':a['init'],'step':step,'prompt_mode':prompt}
                save_checkpoint(a['env'],a['ep']/f'checkpoint_{step:04d}.pkl',meta)
                np.savez_compressed(a['ep']/f'observation_{step:04d}.npz',image=im,tokens=p['token_ids'],hidden=p.get('hidden',np.empty(0)),**{k:v for k,v in before.items() if k!='object_names'})
            obs,reward,done,info=a['env'].step(p['sent_action'].tolist());after=physical_observation(a['env'],obs)
            if 'hidden' in p:a['features'].append(p.pop('hidden'));a['fsteps'].append(step)
            row={**p,'reward':float(reward),'success':bool(done),'proprio':before['proprio'],'object_positions':before['object_positions'],
                'contact_count':before['contact_count'],'qpos':before['qpos'],'qvel':before['qvel'],
                'actuator_ctrl_after':after['actuator_ctrl'],'qpos_after':after['qpos'],'qvel_after':after['qvel'],
                'object_positions_after':after['object_positions'],'contact_count_after':after['contact_count']}
            a['rows'].append(row)
            if keep_images:a['images'].append(im)
            a['obs']=obs
            if done or step==CONF['max_steps']-1:
                arrays={k:np.asarray([r[k] for r in a['rows']]) for k in a['rows'][0]}
                arrays.update(features=np.asarray(a['features']),feature_steps=np.asarray(a['fsteps']),object_names=np.asarray(before['object_names']))
                if keep_images:arrays['images']=np.asarray(a['images'])
                np.savez_compressed(a['ep']/'trajectory.npz',**arrays)
                rr={'task':a['task'],'init':a['init'],'success':bool(done),'steps':step+1,'seconds':time.time()-a['start'],'prompt_mode':prompt,'sample':sample,'valid':True}
                write_json(a['ep']/'result.json',rr);append_json(directory/'episodes.jsonl',rr);result.append(rr)
                print('EPISODE',a['ep'].name,bool(done),step+1,flush=True);a['env'].close()
            else:nxt.append(a)
        active=nxt
        if step%20==0:write_json(directory/'status.json',{'step':step,'active':len(active),'completed':len(result),'unix':time.time()})
    return result
