"""Verify all named tensor dimensions against the installed implementation.
Reads only the header and creates the model on the meta device. No CUDA use.
This check does not replace verifying the entire file SHA-256 in fetch.py.
"""
import os,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(CUDA_VISIBLE_DEVICES='',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',HF_HOME=str(Path.cwd()/'cache'),OMP_NUM_THREADS='1',XDG_CACHE_HOME=str(Path.cwd()/'cache'))
import torch, transformers
from transformers import AutoConfig,Gemma4UnifiedForConditionalGeneration
w=Path('model/model.safetensors')
if not w.exists():w=Path('model/model.tmp')
with w.open('rb')as f:
    n=int.from_bytes(f.read(8),'little')
    head=json.loads(f.read(n))
head.pop('__metadata__',None)
cfg=AutoConfig.from_pretrained('model',local_files_only=True)
# As from_pretrained does, apply the implementation's versioned conversion map.
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
rules=get_checkpoint_conversion_mapping(cfg.model_type)
def mapped_key(k):
    for rule in rules:
        k,_=rule.rename_source_key(k)
    return k
mapped={mapped_key(k):v for k,v in head.items()}
assert len(mapped)==len(head)
print('Built-in conversion rules',len(rules),'renamed keys',len(set(head)-set(mapped)))
head=mapped
with torch.device('meta'):
    model=Gemma4UnifiedForConditionalGeneration(cfg)
dims={k:list(v.shape)for k,v in model.state_dict().items()}
missing=sorted(set(dims)-set(head))
extra=sorted(set(head)-set(dims))
mismatched=sorted(k for k,v in head.items()if k in dims and dims[k]!=v['shape'])
print('Torch',torch.__version__,'Transformers',transformers.__version__,'HF tensors',len(dims),'snapshot tensors',len(head))
print('Expected tied missing?',missing[:5],'tied',cfg.text_config.tie_word_embeddings,'extra',extra[:5],'mismatched',mismatched[:5])
print('Header total bytes',8+n+max(v['data_offsets'][1] for v in head.values()),'on-disk bytes',w.stat().st_size)
assert not extra and not mismatched and (not missing or (cfg.text_config.tie_word_embeddings and missing==['lm_head.weight']))
print('PASS. All provided tensor shapes match.')
