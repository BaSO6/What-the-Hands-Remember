"""Single-item donor and recipient passes for residual swaps. Never mix interventions in a batch."""
import torch,json,sys
from pathlib import Path
from format_m import prompt,sigs,margin
@torch.inference_mode()
def run(e,job):
    if job.get('mode')=='cards':
        import card
        return card.experiment(e)
    out=Path('mech/results')/('single_'+e.name+'.json')
    orig=e.ids; e.ids=[e.t.encode(x,add_special_tokens=False)[-1]for x in ('A','B',' A',' B')]
    layers=e.m.model.language_model.layers;L=len(layers)
    points=[0,L//4,L//2,3*L//4,L-1]
    fmt='slot';xs=[prompt(x,'t',style=fmt)for x in sigs()]
    meta=json.load(open('mech/results/patch_'+e.name+'.json'))[fmt];assert meta['texts']==xs
    loc=meta['loc'];res=dict(points=points,loc=loc,ref={},repeat={},tests=[])
    def calc(i):
        ans=e.infer([([],xs[i])],'read',1)[0]
        assert ans['ntok']==len(meta['tokens0'])
        return margin(ans)
    stored={}
    try:
        for i in [1,2,5,6]:
            handles=[]
            for k in points:
                def get(mod,args,k=k):
                    stored[i,k]=args[0].detach().clone()
                handles.append(layers[k].register_forward_pre_hook(get))
            try:res['ref'][i]=calc(i)
            finally:
                for x in handles:x.remove()
            res['repeat'][i]=calc(i)
        for k in points:
            for i,j,cols in [(5,1,loc['4']),(1,5,loc['4']),(5,6,loc['2']+loc['1']),(6,5,loc['2']+loc['1'])]:
                resrow={'layer':k,'recipient':i,'donor':j}
                for site,pos in [('source',cols),('last',[-1]),('all',slice(None)),('bos',[0])]:
                    def inject(mod,args):
                        x=args[0].clone()
                        x[:,pos]=stored[j,k][:,pos]
                        return (x,)+args[1:]
                    h=layers[k].register_forward_pre_hook(inject)
                    try:resrow[site]=calc(i)
                    finally:h.remove()
                res['tests'].append(resrow)
            print('single-layer-complete',k,flush=True)
        with out.open('x')as f:json.dump(res,f,indent=1)
    finally:e.ids=orig
