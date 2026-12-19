import json,time,sys
from pathlib import Path
from execute_h import execute
from score_h import score
class Control:
    info={'name':'constant'}
    def run(self,x,kind,n,limit=1):
        return [dict(output='L',cutoff=False)for _ in x]
c=dict(name='test_cpu',n=3,seed=7301,query_seed=7615,arms='full,current,code,short,long,recent,uniform,structured,rescue_B,rescue_T,flip_B,flip_T',wb=4,rb=12,fb=3)
execute(c,Control())
score('out/test_cpu','panda/dev/branches.csv')
import torch,transformers
from engine_h import Engine
from stimuli import render,dataset
class Mock:
    def __call__(self,**kw):
        print('batch',kw['input_ids'].shape,'mask',kw['attention_mask'].sum(dim=1).tolist())
        print('tail',repr(e.t.decode(kw['input_ids'][0,-26:].tolist())))
        from types import SimpleNamespace
        return SimpleNamespace(logits=torch.rand(2,1,100))
z=dataset('panda/dev',1,7301)[0]
for name,path in [('qwen','models/qwen4'),('gemma','gemma/model')]:
    e=Engine.__new__(Engine);e.name=name;e.q=name=='qwen';e.m=Mock();e.eos={0}
    e.p=transformers.AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=e.q)
    e.t=e.p.tokenizer;e.t.padding_side='left';e.ids=[0,1,2,3]
    if e.t.pad_token_id is None:e.t.pad_token_id=248044 if e.q else 0
    for kind in ['read','full']:
        images=[render(z,'current')]
        if kind=='full':images.insert(0,render(z))
        print(name,kind)
        e.infer([(images,'test'*n)for n in (1,12)],kind,1)
