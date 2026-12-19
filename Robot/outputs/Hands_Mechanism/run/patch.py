"""Matched residual stream interventions. Fixed-length, simultaneous clean donor rows."""
import torch,json,itertools,time
from pathlib import Path
from format_m import prompt,sigs,margin
@torch.inference_mode()
def run(e,job):
    out=Path('mech/results')/('patch_'+e.name+'.json')
    res={};layers=e.m.model.language_model.layers;L=len(layers)
    old=e.ids
    e.ids=[e.t.encode(x,add_special_tokens=False)[-1]for x in ['A','B',' A',' B']]
    try:
        for style in ['slot','clean','mask','isolate']:
            # binary indices: 4=mark, 2=first, 1=second. 8x4, no left padding.
            texts=[prompt(x,'t',style=style)for x in sigs()]
            args=[[dict(role='user',content=[dict(type='text',text=x)])]for x in texts]
            kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
            kw.update(dict(reasoning_effort='off',padding=True)if e.q else dict(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':70}}))
            tokens=e.p.apply_chat_template(args,**kw)['input_ids']
            loc={b:(tokens[0]!=tokens[b]).nonzero().flatten().tolist()for b in [4,2,1]}
            assert all(len(v)==(0 if style=='isolate' and k==4 else 1)for k,v in loc.items()),loc
            toks=[e.t.decode([v])for v in tokens[0].tolist()]
            tag={'texts':texts,'tokens0':toks,'loc':loc,'tests':[]}
            res[style]=tag
            req=[([],t)for t in texts]*4
            def calc():return [margin(x) for x in e.infer(req,'read',1)]
            ref=calc()
            tag['ref']=ref;tag['repeat']=calc()
            assert len(ref)==32
            for l in sorted(set([0,L//4,L//2,3*L//4,L-1])):
                for kind in ['mark','order']:
                    delta=4 if kind=='mark'else 3
                    slices=[loc[4] if kind=='mark'else loc[2]+loc[1],[-1],list(range(tokens.shape[1])),[0]]
                    called=[]
                    def patch(mod,args):
                        x=args[0]
                        called.append(list(x.shape))
                        assert tuple(x.shape[:2])==(32,tokens.shape[1])
                        h=x.clone()
                        for k,cols in enumerate(slices):
                            if not cols:continue
                            src=[8*k+(i^delta)for i in range(8)]
                            h[8*k:8*k+8,cols]=x[src][:,cols]
                        return (h,)+args[1:]
                    handle=layers[l].register_forward_pre_hook(patch)
                    try:v=calc()
                    finally:handle.remove()
                    assert len(called)==1
                    tag['tests'].append(dict(layer=l,kind=kind,sites=['source','last','all','bos'],value=v))
            print(style,loc,ref[:8],flush=True)
        with out.open('x')as f:json.dump(res,f,indent=1)
    finally:e.ids=old
