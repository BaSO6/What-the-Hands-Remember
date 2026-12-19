"""Paired padding and batch sensitivity on identical AB inputs with optional FP32 LM head."""
import torch,json
from pathlib import Path
from format_m import sigs,prompt
from engine_h import Engine
@torch.inference_mode()
def run(e,job):
    if job.get('mode')=='pathway':
        import pathway
        return pathway.run(e,job)
    out=Path('mech/results')/('numeric_'+e.name+'.jsonl')
    ids=[e.t.encode(x,add_special_tokens=False)[-1]for x in ['A','B',' A',' B']]
    w=e.m.lm_head.weight[ids].float()
    cap=getattr(e.m.config.get_text_config(),'final_logit_softcapping',None)
    def measure(xs,pad):
        msgs=[[dict(role='user',content=[dict(type='text',text=x)])]for x in xs]
        kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
        kw.update(dict(reasoning_effort='off',padding=True)if e.q else dict(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':70}}))
        ins=e.p.apply_chat_template(msgs,**kw)
        n=ins['input_ids'].shape[-1]
        assert ins['attention_mask'].min()==1
        for k,v in ins.items():
            assert v.ndim==2
            ins[k]=torch.nn.functional.pad(v,(pad,0),value=e.t.pad_token_id if k=='input_ids'else 0).to('cuda')
        val=[]
        def grab(mod,args):
            h=args[0][:,-1,:].float()
            v=h@w.T
            if cap:v=torch.tanh(v/cap)*cap
            val.append(v.cpu().tolist())
        hh=e.m.lm_head.register_forward_pre_hook(grab)
        try:a=e.m(**ins,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        finally:hh.remove()
        assert len(val)==1
        return [dict(n=n,pad=pad,batch=len(xs),bf16=a[i,ids].tolist(),head32=val[0][i],output=e.t.decode([int(a[i].argmax())]))for i in range(len(xs))]
    res=[]
    for style in ['slot','clean','isolate']:
        for f in 'bt':
            words=[x for x in sigs() if x[2]in ('AB','BA')]
            xs=[prompt(x,f,style=style)for x in words]
            for batch,pad in [(1,0),(4,0),(32,0),(4,4),(4,16),(4,32),(4,64)]:
                vv=[measure([x],pad)[0]for x in xs] if batch==1 else measure(xs*(batch//4),pad)[:4]
                for x,v in zip(words,vv):res.append(dict(style=style,f=f,word=x[0]+x[2],**v))
    with out.open('x')as fp:
        for r in res:fp.write(json.dumps(r)+'\n')
