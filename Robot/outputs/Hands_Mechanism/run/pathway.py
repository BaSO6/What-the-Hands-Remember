"""Qwen only. Independent interventions on embeddings and PLE lookup; no parameter changes."""
from pathlib import Path
from format_m import sigs,prompt,margin
import torch,json
@torch.inference_mode()
def run(e,job):
    assert e.q
    ids=e.ids
    e.ids=[e.t.encode(x,add_special_tokens=False)[-1]for x in ['A','B',' A',' B']]
    layers=e.m.model.language_model.layers
    route=[l.ple.ple_embedding for l in layers if getattr(l,'ple',None)is not None]
    assert len(route)==1
    out=Path('mech/results/routes.json')
    data={}
    try:
        for form in ['slot','clean','mask','card']:
            texts=[prompt(x,'t',style=form) for x in sigs()]
            clean={};stored={}
            def calc(i):
                return margin(e.infer([([],texts[i])],'read',1)[0])
            for i in [1,2,5,6]:
                def save_x(mod,args):stored[i,0]=args[0].clone()
                def save_ple(mod,args,y):stored[i,1]=y.clone()
                a=layers[0].register_forward_pre_hook(save_x)
                b=route[0].register_forward_hook(save_ple)
                try:clean[i]=calc(i)
                finally:a.remove();b.remove()
            effects=[]
            for i in [1,2,5,6]:
                for j in [i^4,i^3]:
                    vals=[]
                    for u,v in [(0,0),(1,0),(0,1),(1,1)]:
                        def replace_x(mod,args):return (stored[j if u else i,0].clone(),)+args[1:]
                        def replace_ple(mod,args,y):return stored[j if v else i,1].clone()
                        a=layers[0].register_forward_pre_hook(replace_x)
                        b=route[0].register_forward_hook(replace_ple)
                        try:vals.append(calc(i))
                        finally:a.remove();b.remove()
                    effects.append(dict(recipient=i,donor=j,kind='mark'if i^j==4 else 'order',
                        margins=vals,placebo_ok=vals[0]==clean[i],joint_ok=vals[-1]==clean[j]))
            data[form]=dict(ref=clean,tests=effects)
            print('pathway',form,len(effects),flush=True)
        with out.open('x')as f:json.dump(data,f,indent=1)
    finally:e.ids=ids
