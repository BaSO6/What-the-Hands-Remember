from items import *
import time,os
def make(model):
    import torch
    from engine_h import Engine
    e=Engine(model)
    groups=[[t[0]for v in [d,' '+d]for t in [e.t.encode(v,add_special_tokens=False)]if len(t)==1]for d in '12']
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
    (D/(model+'_config.json')).write_text(json.dumps(dict(model=model,digit_ids=groups,hw=e.info['hw'],version=e.info['transformers'])))
    return call
def run(model,call,bs):
    for ds in ('libero','flickr'):
        st=time.time()
        path=D/f'{model}_{ds}.jsonl'
        done={tuple(json.loads(row)['id'])for row in path.read_text().splitlines()}if path.exists()else set()
        items=[r for r in requests(ds) if r[0] not in done]
        j=0
        with path.open('a')as f:
            while j<len(items):
                part=items[j:j+bs]
                try:
                    records=call([x[1]for x in part])
                except Exception as err:
                    if 'out of memory'not in str(err).lower()or bs<=1:raise
                    bs=max(1,bs//2);print('reduce batch',bs,flush=True);continue
                assert len(records)==len(part)
                for (key,_),(z,raw)in zip(part,records):
                    f.write(json.dumps(dict(id=key,scores=z,raw=raw))+'\n')
                f.flush();j+=len(part)
                if j%96<bs or j==len(items)or j==bs:print(ds,j,len(items),round(time.time()-st,2),flush=True)
        assert len(path.read_text().splitlines())==12*len(load(ds))
        print(ds,'locked',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':
    assert hashes()==json.loads((D/'language.lock').read_text())
    m=sys.argv[1]
    if m=='intern':
        sys.path.insert(0,str(D/'third'))
        from third_model import get_interleaved
        run(m,get_interleaved,12)
    else:run(m,make(m),24)
