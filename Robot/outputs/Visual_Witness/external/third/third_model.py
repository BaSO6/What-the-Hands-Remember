"""Two-choice image scoring on OpenGVLab/InternVL3_5-2B-HF, pinned to public HF revision 3f301ffc.

Importing this module does not load the model. All model files are local.
Control GPU visibility from the launcher. Set INTERNVL_DEVICE=cpu for an explicit CPU test.
"""
import os
from functools import lru_cache
from pathlib import Path
import torch
from transformers import AutoProcessor, InternVLForConditionalGeneration

MODEL=Path(os.getenv('INTERNVL_DIR',str(Path.home()/'work/hands_20261218/models/InternVL3_5-2B-HF')))
CHOICES=('1','2')

@lru_cache(None)
def processor():
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    p.tokenizer.padding_side='left'
    if p.tokenizer.pad_token_id is None:p.tokenizer.pad_token=p.tokenizer.eos_token
    return p

@lru_cache(None)
def option_ids():
    p=processor()
    def enc(s):return p.tokenizer.encode(s,add_special_tokens=False)
    ids=tuple(tuple(sorted({z[0] for z in (enc(s),enc(' '+s)) if len(z)==1})) for s in CHOICES)
    if not all(ids):raise RuntimeError('Missing single-token option')
    return ids

@lru_cache(None)
def model():
    device=os.getenv('INTERNVL_DEVICE','cuda')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. For an explicit CPU verification set INTERNVL_DEVICE=cpu.')
    return InternVLForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,
        use_kernels=False,trust_remote_code=False).eval().to(device)

def encode(requests):
    p=processor()
    questions=[];flat=[]
    for req in requests:
        if len(req)==2:
            images,text=req;labels=['']*len(images)
        else:
            images,labels,text=req
        if len(images)!=len(labels):raise ValueError('One label is required per image.')
        if not isinstance(text,str):raise TypeError('text must be a Python str')
        if not 1<=len(images)<=8:raise ValueError('Pass 1 to 8 PIL images')
        imgs=[im.convert('RGB')for im in images]
        content=[]
        for label in labels:
            if label:content.append(dict(type='text',text=label))
            content.append(dict(type='image'))
        content.append(dict(type='text',text=text))
        questions.append(p.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True))
        flat.extend(imgs)
    z=p(text=questions,images=flat,return_tensors='pt',padding=True,images_kwargs={'crop_to_patches':False,'max_patches':1})
    assert tuple(z['pixel_values'].shape)==(len(flat),3,448,448)
    assert (z['input_ids']==151671).sum(1).tolist()==[256*len(r[0])for r in requests]
    assert z['input_ids'].shape[0]==len(requests)
    assert z['attention_mask'][:,-1].all()
    return z

@torch.inference_mode()
def get_batch_scores(requests,*,include_multitoken_space=False):
    """Return [score_1,score_2] for each (list_of_PIL_images, exact_prompt) pair.

    Default scores are raw next-token logits. Include all valid one-token forms of each
    choice, including leading-space tokens when they exist. If the optional alternate
    mode is used, scores become max log probabilities for exact bare/space strings.
    Never merge these two scoring definitions in one comparison.
    """
    if not requests:return []
    m=model()
    z={k:v.to(device=m.device,dtype=m.dtype if torch.is_floating_point(v)else v.dtype)for k,v in encode(requests).items()}
    ids=option_ids()
    if include_multitoken_space:
        tok=processor().tokenizer
        enc=lambda s:tok.encode(s,add_special_tokens=False)
        assert enc(' ')==[220] and [enc(' '+s)for s in CHOICES]==[[220,16],[220,17]]
        for key,x in [('input_ids',220),('attention_mask',1)]:
            z[key]=torch.cat([z[key],torch.full_like(z[key][:,:1],x)],1)
        lp=m(**z,logits_to_keep=2,use_cache=False).logits.float().log_softmax(-1)
        s=torch.maximum(lp[:,0,[16,17]],lp[:,0,220:221]+lp[:,1,[16,17]])
    else:
        raw=m(**z,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
        s=torch.stack([raw[:,list(t)].amax(1) for t in ids],1)
    if not torch.isfinite(s).all():raise FloatingPointError('Non-finite score')
    return s.cpu().tolist()

def get_scores(images,text):
    return get_batch_scores([(images,text)])[0]

def get_scores_with_space(images,text):
    return get_batch_scores([(images,text)],include_multitoken_space=True)[0]

@torch.inference_mode()
def _interleaved(batch):
    m=model()
    z={k:v.to(device=m.device,dtype=m.dtype if torch.is_floating_point(v)else v.dtype)for k,v in encode(batch).items()}
    raw=m(**z,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
    if not torch.isfinite(raw).all():raise FloatingPointError('Non-finite logits')
    scores=torch.stack([raw[:,list(t)].amax(1)for t in option_ids()],1).cpu().tolist()
    top=raw.argmax(1).cpu().tolist()
    tok=processor().tokenizer
    return [(row,tok.decode([k],skip_special_tokens=False,clean_up_tokenization_spaces=False))for row,k in zip(scores,top,strict=True)]

def get_interleaved(batch):
    """Return one ([logit_1,logit_2],unrestricted_raw_top1_string) for each (PILs,labels,question).

    Each label is inserted verbatim before its image. No special tokens are stripped.
    One 448x448 tile per image. Image count can vary in the same batch.
    """
    if not batch:return []
    if not all(len(r)==3 for r in batch):raise ValueError('Expected (images,labels,question) triples.')
    try:return _interleaved(batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1:raise
    torch.cuda.empty_cache()
    k=len(batch)//2
    return get_interleaved(batch[:k])+get_interleaved(batch[k:])

if __name__=='__main__':
    from PIL import Image
    import sys
    rgb=[Image.new('RGB',(320,240),c)for c in ('red','blue','green')]
    req=[(rgb[:2],'Which image is red? Answer 1 or 2.'),(rgb,'Which of the first two images is blue? Answer 1 or 2.')]
    p=processor();z=encode(req)
    print('processor',p.__class__.__name__,option_ids(),{k:tuple(t.shape)for k,t in z.items()},flush=True)
    print('tokenization',{s:p.tokenizer.encode(s,add_special_tokens=False)for s in ('1',' 1','2',' 2')},flush=True)
    batch=[(a,['Image %d: '%(j+1)for j in range(len(a))],b)for a,b in req]*4
    z=encode(batch)
    print('interleaved',len(batch),{k:tuple(t.shape) for k,t in z.items()},flush=True)
    if '--forward' in sys.argv:
        print('batch scores and raw top token',get_interleaved(batch),flush=True)
        print('next-token logits',get_batch_scores(req),flush=True)
        print('max log probabilities',get_batch_scores(req,include_multitoken_space=True),flush=True)
