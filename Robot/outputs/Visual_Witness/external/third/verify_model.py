"""CPU-only check of native Transformers key conversions, processor order and option IDs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['INTERNVL_DEVICE']='cpu'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from third_model import *
from PIL import Image
from importlib.metadata import version
import hashlib,json

def validate():
    m,load=InternVLForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',
        use_kernels=False,trust_remote_code=False,local_files_only=True,output_loading_info=True)
    assert not any(load.get(k)for k in ['unexpected_keys','missing_keys','mismatched_keys','error_msgs']),str(load)[:1700]
    rgb=[Image.new('RGB',(320,240),c)for c in ('red','green','blue')]
    batch=[(rgb[:n],['Image %d: '%(j+1)for j in range(n)],'Which is green? Answer 1 or 2.')for n in (2,3)]*4
    z=encode(batch)
    assert tuple(z['pixel_values'].shape)==(20,3,448,448)
    assert option_ids()==((16,),(17,))
    tok=processor().tokenizer
    assert [tok.encode(s,add_special_tokens=False)for s in (' 1',' 2')]==[[220,16],[220,17]]
    a=tok.decode(z['input_ids'][1]).replace('<IMG_CONTEXT>'*256,'[256 visual tokens]')
    assert 'Image 1: <img>[256 visual tokens]</img>\nImage 2: <img>[256 visual tokens]</img>\nImage 3: <img>[256 visual tokens]</img>\nWhich is green?' in a
    print(json.dumps(dict(torch=version('torch'),transformers=version('transformers'),
        dtype=str(m.dtype),device=str(m.device),num_parameters=sum(v.numel()for v in m.parameters()),state_keys=len(m.state_dict()),
        model_type=m.config.model_type,vision=m.config.vision_config.model_type,language=m.config.text_config.model_type,
        batch_size=8,input_shapes={k:list(v.shape)for k,v in z.items()},
        sample_template=a,option_ids=option_ids(),missing_keys=0,unexpected_keys=0,mismatched_keys=0,forward_pass=False,
        scorer_sha256=hashlib.sha256(Path(__file__).with_name('third_model.py').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':validate()
