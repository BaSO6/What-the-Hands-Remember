"""Official-compatible OpenVLA/LIBERO runtime with explicit diagnostic outputs."""
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('LIBERO_CONFIG_PATH',str(ROOT/'config/libero'))

import numpy as np


def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(jsonable(value),indent=2,ensure_ascii=False))
    temp.replace(path)


def append_json(path,value):
    with open(path,'a') as f:f.write(json.dumps(jsonable(value),ensure_ascii=False)+'\n')


def configure_libero():
    import yaml
    base=ROOT/'vendor/LIBERO/libero/libero'
    cfg={'benchmark_root':str(base),'bddl_files':str(base/'bddl_files'),
         'init_states':str(base/'init_files'),'assets':str(base/'assets'),
         'datasets':str(ROOT/'datasets/LIBERO')}
    path=Path(os.environ['LIBERO_CONFIG_PATH']);path.mkdir(parents=True,exist_ok=True)
    (path/'config.yaml').write_text(yaml.safe_dump(cfg))
    sys.path.insert(0,str(ROOT/'vendor/LIBERO'))


def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def create_env(task_id,suite='libero_spatial',seed=0):
    configure_libero()
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    tasks=benchmark.get_benchmark_dict()[suite]()
    task=tasks.get_task(task_id)
    path=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(path),camera_heights=256,camera_widths=256)
    env.seed(seed)
    return env,task,tasks.get_task_init_states(task_id)


_tf=None
def official_image(obs,center_crop=True):
    """Match OpenVLA's JPEG + Lanczos3 + TF crop_and_resize pipeline."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(2)
        _tf=tf
    tf=_tf
    x=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
    x=tf.io.decode_image(tf.image.encode_jpeg(x),expand_animations=False,dtype=tf.uint8)
    x=tf.image.resize(x,(224,224),method='lanczos3',antialias=True)
    x=tf.cast(tf.clip_by_value(tf.round(x),0,255),tf.uint8)
    if center_crop:
        x=tf.image.convert_image_dtype(x,tf.float32)
        side=np.sqrt(.9);offset=(1-side)/2
        x=tf.image.crop_and_resize(x[None],[[offset,offset,offset+side,offset+side]],[0],(224,224))[0]
        x=tf.image.convert_image_dtype(tf.clip_by_value(x,0,1),tf.uint8,saturate=True)
    return x.numpy()


def physical_observation(env,obs):
    inner=env.env
    keys=sorted(inner.obj_body_id)
    poses=np.array([env.sim.data.body_xpos[inner.obj_body_id[k]].copy() for k in keys])
    return {'proprio':np.concatenate([obs['robot0_eef_pos'],obs['robot0_eef_quat'],obs['robot0_gripper_qpos']]),
            'object_names':keys,'object_positions':poses,
            'qpos':env.sim.data.qpos.copy(),'qvel':env.sim.data.qvel.copy(),
            'actuator_ctrl':env.sim.data.ctrl.copy(),
            'contact_count':int(env.sim.data.ncon)}


def save_checkpoint(env,path,meta):
    """Save physical state, controller numeric state, observables and RNG state."""
    inner=env.env
    controllers=[]
    for robot in env.robots:
        attrs={}
        for k,v in robot.controller.__dict__.items():
            if isinstance(v,(np.ndarray,float,int,bool,str,type(None))):attrs[k]=copy.deepcopy(v)
        recent={k:copy.deepcopy(v) for k,v in robot.__dict__.items() if k.startswith('recent_')}
        controllers.append({'attributes':attrs,'recent':recent})
    state={'sim_state':env.get_sim_state().copy(),'controllers':controllers,
           'timestep':getattr(inner,'timestep',0),'cur_time':getattr(inner,'cur_time',0),
           'done':getattr(inner,'done',False),'obs_cache':copy.deepcopy(getattr(inner,'_obs_cache',{})),
           'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'meta':meta}
    # Observable filters/sampling clocks affect reproducibility; sensors contain bound methods,
    # so snapshot only their non-callable value fields, never the simulator references.
    state['observables']={}
    for name,obj in getattr(inner,'_observables',{}).items():
        state['observables'][name]={k:copy.deepcopy(v) for k,v in obj.__dict__.items()
             if isinstance(v,(np.ndarray,float,int,bool,str,type(None)))}
    Path(path).write_bytes(pickle.dumps(state,protocol=4))


def restore_checkpoint(env,path,refresh=False):
    state=pickle.loads(Path(path).read_bytes())
    env.set_state(state['sim_state']);env.sim.forward()
    inner=env.env
    for robot,saved in zip(env.robots,state['controllers']):
        for k,v in saved['attributes'].items():setattr(robot.controller,k,copy.deepcopy(v))
        for k,v in saved['recent'].items():setattr(robot,k,copy.deepcopy(v))
    for k in ['timestep','cur_time','done']:setattr(inner,k,state[k])
    inner._obs_cache=copy.deepcopy(state['obs_cache'])
    for name,fields in state['observables'].items():
        if name in inner._observables:
            for k,v in fields.items():setattr(inner._observables[name],k,copy.deepcopy(v))
    np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    # Normal step returns a cached camera observation. Forcing a re-render here
    # changes its sampling time even when physical state is identical.
    if refresh:
        env._post_process();env._update_observables(force=True)
    return inner._get_observations(),state['meta']


def perturb_object(env,object_name,axis,offset):
    obj=env.env.objects_dict[object_name]
    joint=obj.joints[-1]
    qpos=env.sim.data.get_joint_qpos(joint).copy()
    if qpos.size!=7:raise ValueError('Position intervention requires a free joint')
    qpos[axis]+=offset
    env.sim.data.set_joint_qpos(joint,qpos);env.sim.forward()
    env._post_process();env._update_observables(force=True)
    return env.env._get_observations()


class OpenVLARuntime:
    def __init__(self,device='cuda:0',attention='sdpa',precision='bfloat16'):
        import torch
        from transformers import AutoTokenizer
        from PIL import Image
        self.torch=torch;self.Image=Image;self.device=device;self.dtype=getattr(torch,precision)
        code=ROOT/'models/openvla-code'
        spec=importlib.util.spec_from_file_location('coupling_vla',code/'__init__.py',submodule_search_locations=[str(code)])
        package=importlib.util.module_from_spec(spec);sys.modules['coupling_vla']=package;spec.loader.exec_module(package)
        cfg=importlib.import_module('coupling_vla.configuration_prismatic')
        mod=importlib.import_module('coupling_vla.modeling_prismatic')
        proc=importlib.import_module('coupling_vla.processing_prismatic')
        model_path=ROOT/'models/openvla-spatial'
        config=cfg.OpenVLAConfig.from_pretrained(model_path,local_files_only=True)
        config.text_config._attn_implementation=attention
        self.model=mod.OpenVLAForActionPrediction.from_pretrained(model_path,config=config,
             attn_implementation=attention,torch_dtype=self.dtype,low_cpu_mem_usage=True,local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        image_processor=proc.PrismaticImageProcessor.from_pretrained(model_path,local_files_only=True)
        self.processor=proc.PrismaticProcessor(image_processor=image_processor,tokenizer=tokenizer)
        self.action_ids=np.arange(self.model.vocab_size-self.model.config.n_action_bins,self.model.vocab_size)
        self.action_index=torch.tensor(self.action_ids,device=device)
        self.action_dim=self.model.get_action_dim('libero_spatial')

    def inputs(self,image,instruction):
        torch=self.torch
        prompt=f'In: What action should the robot take to {instruction.lower()}?\nOut:'
        x=self.processor(prompt,self.Image.fromarray(image).convert('RGB')).to(self.device,dtype=self.dtype)
        if int(x['input_ids'][0,-1])!=29871:
            x['input_ids']=torch.cat([x['input_ids'],torch.tensor([[29871]],device=self.device)],dim=1)
            if 'attention_mask' in x:
                x['attention_mask']=torch.cat([x['attention_mask'],torch.ones((1,1),device=self.device,dtype=x['attention_mask'].dtype)],dim=1)
        return x

    def decode(self,token_ids):
        indices=np.clip(self.model.vocab_size-np.asarray(token_ids)-1,0,len(self.model.bin_centers)-1)
        normalized=self.model.bin_centers[indices]
        stats=self.model.get_action_stats('libero_spatial')
        mask=np.array(stats.get('mask',np.ones(self.action_dim,dtype=bool)))
        raw=np.where(mask,.5*(normalized+1)*(np.array(stats['q99'])-np.array(stats['q01']))+np.array(stats['q01']),normalized)
        sent=raw.copy();sent[-1]=-np.sign(2*sent[-1]-1)
        return raw,sent

    def predict(self,image,instruction,layers=()):
        torch=self.torch;x=self.inputs(image,instruction)
        start=time.perf_counter()
        with torch.inference_mode():
            out=self.model.generate(**x,max_new_tokens=self.action_dim,do_sample=False,use_cache=True,
                 output_scores=True,output_hidden_states=bool(layers),return_dict_in_generate=True)
        tokens=out.sequences[0,-self.action_dim:].detach().cpu().numpy()
        scores=torch.stack([s[0].float() for s in out.scores])
        logp=scores.log_softmax(-1)
        valid_logits=scores.index_select(-1,self.action_index)
        valid_prob=valid_logits.softmax(-1)
        entropy=-(logp.exp()*logp).sum(-1)
        chosen=logp[torch.arange(self.action_dim,device=self.device),torch.tensor(tokens,device=self.device)]
        result={'token_ids':tokens,'valid_logits':valid_logits.cpu().numpy(),
            'valid_probabilities':valid_prob.cpu().numpy(),
            'valid_probability_mass':logp.exp().index_select(-1,self.action_index).sum(-1).cpu().numpy(),
            'entropy_full_vocab':entropy.cpu().numpy(),'chosen_log_probabilities':chosen.cpu().numpy(),
            'inference_seconds':time.perf_counter()-start}
        if layers:
            # First action readout is available before any action token is generated.
            result['hidden']=np.stack([out.hidden_states[0][i][0,-1].float().cpu().numpy() for i in layers]).astype(np.float16)
        result['raw_action'],result['sent_action']=self.decode(tokens)
        return result

    def score_fixed_prefix(self,image,instruction,action_tokens,layers=(),attention=False,gradient=False,return_raw=False):
        """Teacher-force the *same* action prefix for valid input comparisons."""
        torch=self.torch;x=self.inputs(image,instruction);prefix_len=x['input_ids'].shape[1]
        prefix=torch.as_tensor(action_tokens[:-1],device=self.device).long()[None]
        x['input_ids']=torch.cat([x['input_ids'],prefix],dim=1)
        if 'attention_mask' in x:
            x['attention_mask']=torch.cat([x['attention_mask'],torch.ones_like(prefix)],dim=1)
        if gradient:x['pixel_values'].requires_grad_(True)
        manager=torch.enable_grad() if gradient else torch.inference_mode()
        with manager:
            out=self.model(**x,use_cache=False,output_hidden_states=bool(layers),output_attentions=attention,return_dict=True)
        image_tokens=out.logits.shape[1]-x['input_ids'].shape[1]
        start=prefix_len+image_tokens-1
        logits=out.logits[0,start:start+self.action_dim].float()
        valid_logits=logits.index_select(-1,self.action_index)
        result={'valid_logits':valid_logits.detach().cpu().numpy(),
                'valid_probabilities':valid_logits.softmax(-1).detach().cpu().numpy(),
                'prefix_length':prefix_len,'image_tokens':image_tokens}
        if layers:
            result['hidden']=np.stack([out.hidden_states[i][0,start].detach().float().cpu().numpy() for i in layers])
        if gradient or return_raw:return result,out,x,start
        return result


def source_hashes():
    files=[p for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('._')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    snapshot=ROOT/'manifests/code_snapshots'/digest;snapshot.mkdir(parents=True,exist_ok=True)
    for p in files:
        destination=snapshot/p.name
        if not destination.exists():destination.write_bytes(p.read_bytes())
    return hashes
