"""Smoke test for vision processing and model import only. No CUDA allocation or weight loading."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(CUDA_VISIBLE_DEVICES='',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',HF_HOME=str(Path.cwd()/'cache'),OMP_NUM_THREADS='1',XDG_CACHE_HOME=str(Path.cwd()/'cache'))
import torch, transformers
from PIL import Image
print('torch',torch.__version__,'transformers',transformers.__version__)
from transformers import AutoProcessor,Gemma4UnifiedForConditionalGeneration
p=AutoProcessor.from_pretrained('model',local_files_only=True)
p.tokenizer.padding_side='left'
print(type(p).__name__,type(p.image_processor).__name__)
print('tokens',[(z,p.tokenizer.encode(z,add_special_tokens=False)) for z in ('L','R',' L',' R')])
im=Image.new('RGB',(504,336),'red')
for n in [1,2,8]:
    msgs=[{'role':'user','content':[{'type':'image','image':im}for _ in range(n)]+[{'type':'text','text':'Choose L or R.'}]}]
    inp=p.apply_chat_template([msgs,msgs],tokenize=True,return_dict=True,return_tensors='pt',processor_kwargs={'padding': True},add_generation_prompt=True,enable_thinking=False)
    print('images per query',n,{k:(list(v.shape),str(v.dtype))for k,v in inp.items()})
    print('last',repr(p.decode(inp['input_ids'][0,-22:],skip_special_tokens=False)))
for budget in (70,140):
    a=[{'role':'user','content':[{'type':'image','image':im}]*4+[{'type':'text','text':'Choose L or R.'}]}]
    b=[{'role':'user','content':[{'type':'image','image':im}]*4+[{'type':'text','text':'Read instructions first, then choose L or R.'}]}]
    inp=p.apply_chat_template([a,b],tokenize=True,return_dict=True,return_tensors='pt',processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':budget}},add_generation_prompt=True,enable_thinking=False)
    print('compact budget',budget,'pixels',list(inp.pixel_values.shape),'sequence',list(inp.input_ids.shape),'mask',inp.attention_mask[:,0].tolist())
    assert inp.pixel_values.shape[1]==budget and inp.attention_mask[:,0].tolist()==[0,1]
