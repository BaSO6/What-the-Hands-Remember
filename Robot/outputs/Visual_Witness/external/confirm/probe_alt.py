from items import *
import time,os
def make(model,tokens,e):
    import torch
    from engine_h import Engine
    if e is None:e=Engine(model)
    groups=[[t[0]for v in [d]for t in [e.t.encode(v,add_special_tokens=False)]if len(t)==1]for d in tokens]
    assert min(map(len,groups))>=1
    print('digit ids',groups,flush=True)
    @torch.inference_mode()
    def call(batch):
        msgs=[]
        for imgs,names,text in batch:
            content=[]
            for im,name in zip(imgs,names):
                content.extend([dict(type='text',text=name),dict(type='image',image=im)])
            content.append(dict(type='text',text=text))
            msgs.append([dict(role='user',content=content)])
        kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
        if e.q:kw.update(reasoning_effort='off',padding=True)
        else:kw.update(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':70}})
        ins=e.p.apply_chat_template(msgs,**kw)
        ins={k:v.to(device='cuda',dtype=torch.bfloat16 if torch.is_floating_point(v)else v.dtype)for k,v in ins.items()}
        if 'pixel_values'not in ins:raise RuntimeError('No image inputs')
        logits=e.m(**ins,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
        assert torch.isfinite(logits).all()
        scores=torch.stack([logits[:,g].max(1).values for g in groups],1).tolist()
        top=[e.t.decode([k],skip_special_tokens=False)for k in logits.argmax(1).tolist()]
        return list(zip(scores,top))
    (D/'confirm'/(model+tokens+'_config.json')).write_text(json.dumps(dict(model=model,digit_ids=groups,hw=e.info['hw'],version=e.info['transformers'])))
    return call,e
