"""E1 frozen checkpoint and single-frame reconstruction. Run from Robot root."""
import os, sys, json, time, hashlib, importlib.util, importlib, itertools
from pathlib import Path
import numpy as np
import torch
from PIL import Image
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from transformers import AutoTokenizer

ROOT=Path.cwd()
STORE=ROOT/'work/g12'
G=ROOT/'outputs/ActionGeometry'
RAW=ROOT/'work/e1/raw'
OUT=ROOT/'outputs/JointKV'
sys.path.insert(0,str(G))
from action_grid import Grid
def read(p):return json.loads(p.read_text())
def dump(path,x):
    with path.open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=1)
def sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()
def require(ok,why):
    if not ok:raise RuntimeError(str(why))
def prep():
    require(__debug__,'use normal python')
    meta=read(RAW/'runs/preflight/environment.json')
    for k,v in meta['assets'].items():
        p=STORE/('code' if 'openvla-code/' in k else 'model')/Path(k).name
        if p.suffix!='.safetensors':
            require(hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256'],p)
    code=STORE/'code'
    spec=importlib.util.spec_from_file_location('dev31_vla',code/'__init__.py',submodule_search_locations=[str(code)])
    pkg=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=pkg
    spec.loader.exec_module(pkg)
    conf=importlib.import_module('dev31_vla.configuration_prismatic')
    mod=importlib.import_module('dev31_vla.modeling_prismatic')
    proc=importlib.import_module('dev31_vla.processing_prismatic')
    key=STORE/'model'
    config=conf.OpenVLAConfig.from_pretrained(key,local_files_only=True)
    processor=proc.PrismaticProcessor(
        image_processor=proc.PrismaticImageProcessor.from_pretrained(key,local_files_only=True),
        tokenizer=AutoTokenizer.from_pretrained(key,local_files_only=True))
    return processor,config,mod,Grid(meta)

def load_model(cfg,mod,device):
    import subprocess
    subprocess.run([sys.executable,'-B',str(OUT/'weights.py'),str(STORE),'--offline'], check=True)
    model,info=mod.OpenVLAForActionPrediction.from_pretrained(
        STORE/'model',config=cfg,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
        low_cpu_mem_usage=True,local_files_only=True,output_loading_info=True)
    require(not any(info.values()),info)
    model.norm_stats=read(STORE/'model/dataset_statistics.json')
    model.requires_grad_(False).eval()
    model.to(device)
    require(type(model.language_model.model.layers[0].self_attn).__name__=='LlamaSdpaAttention','sdpa')
    return model

def frame(processor,name,device):
    folder,=(RAW/'runs').glob('e1_dev40_*/*_'+name)
    world=read(folder/'world.json')
    tick=read(folder/'RESULTS.json')['trigger_tick']
    with (folder/'A_native.jsonl').open() as f:row=json.loads(next(itertools.islice(f,tick,None)))
    with np.load(folder/'A_native_external_history.npz',allow_pickle=False) as z:im=z['images'][tick]
    require(sha(im)==row['image_sha'] and tick==row['tick'],'image')
    text='In: What action should the robot take to '+world['language'].lower()+'?\nOut:'
    inputs=processor(text,Image.fromarray(im)).to(device,dtype=torch.bfloat16)
    for key,arr in [('input_ids_sha',inputs['input_ids']),('pixel_tensor_sha',inputs['pixel_values'].float())]:
        require(sha(arr.cpu().numpy())==row[key],(name,key,sha(arr.cpu().numpy()),row[key]))
    return world,row,inputs

def design(name):
    with (G/'data/commands.jsonl').open() as f:
        rows=[r for r in map(json.loads,f) if r['world'].endswith(name)]
    require(len(rows)==56,name)
    return rows

if __name__=='__main__':
    processor,cfg,mod,grid=prep()
    for w in read(RAW/'E1_FREEZE.json')['worlds']:
        name=w['world'][-6:]
        _,row,inputs=frame(processor,name,'cpu')
        print(name,row['token_ids'],inputs.input_ids.shape)
