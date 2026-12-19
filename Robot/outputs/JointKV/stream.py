"""Layerwise evaluation of original HF modules on a trie of unbatched prefixes.
Each node uses a singleton query and exactly its parent K/V. No paths mixed.
"""
from native import *
from transformers.cache_utils import DynamicCache
from collections import Counter
import argparse

PICKS=('26_t06','21_t01','22_t02','35_t05')
LAYERS=(15,23,31)
def make_cache(layer,prev):
    c=DynamicCache()
    c.key_cache=[None]*layer
    c.value_cache=[None]*layer
    if prev is not None:
        c.key_cache.append(prev[0])
        c.value_cache.append(prev[1])
        c._seen_tokens=prev[0].shape[-2]
    return c

def step(block,x,pair,pos):
    i=block.self_attn.layer_idx
    c=make_cache(i,pair)
    y=block(x,attention_mask=None,position_ids=pos[None,:],past_key_value=c,
            output_attentions=False,use_cache=True,cache_position=pos)[0]
    return y,c[i]

def support(name,mug,expand=False):
    paths=set()
    for row in design(name):
        tok=tuple(row['token_ids'][:6])
        require(min(tok)>31745 and max(tok)<=31999,'unsupported endpoint')
        paths.add(tok)
        if 31999 in tok:
            require(name=='31_t01' and tok[2]==31999 and tok.count(31999)==1,'boundary')
            if expand:
                paths.update(tok[:2]+(j,)+tok[3:] for j in range(32000,32064))
    if name=='26_t06' and mug:
        tok=tuple(design(name)[0]['token_ids'])
        paths.update(tok[:3]+(tok[3]+u,tok[4]-v,tok[5]) for u,v in itertools.product(range(13),repeat=2))
    return sorted({p[:k] for p in paths for k in range(7)})

class Panel:
    def __init__(self,name,inputs,row,pix,m,dev,mug,expand):
        self.row,self.name=row,name
        tok=inputs['input_ids']
        if tok[0,-1].item()!=29871:tok=torch.cat((tok,tok.new_tensor([[29871]])),dim=1)
        emb=m.get_input_embeddings()(tok)
        self.prompt=torch.cat([emb[:,:1],pix,emb[:,1:]],dim=1)
        self.n=self.prompt.shape[1]
        self.nodes=support(name,mug,expand)
        self.index={t:i for i,t in enumerate(self.nodes)}
        self.x=m.get_input_embeddings()(torch.tensor([t[-1] for t in self.nodes[1:]],device=dev)).unsqueeze(1)
        self.pos=[torch.arange(self.n,device=dev)]+[torch.tensor([self.n+j],device=dev) for j in range(6)]

    def evolve(self,block,where):
        layer=block.self_attn.layer_idx
        capture=self.name in PICKS and layer in LAYERS
        self.prompt,p=step(block,self.prompt,None,self.pos[0])
        stack=[p]
        out=[]
        suffix=[]
        for i,path in enumerate(self.nodes[1:]):
            n=len(path)
            del stack[n:]
            y,s=step(block,self.x[i:i+1],stack[-1],self.pos[n])
            stack.append(s)
            out.append(y)
            if capture:
                suffix.append(torch.stack([kv[0,:,-1,:] for kv in s]))
        if capture:
            torch.save(dict(prompt=tuple(t.contiguous().cpu() for t in p),nodes=self.nodes,
                            inputs=self.x.cpu(),suffix=torch.stack(suffix).cpu()),
                       where/f'{self.name}_L{layer}.pt')
        self.x=torch.cat(out,dim=0)

    def finish(self,lm,where):
        # Pre-fill lm_head applied to the entire multimodal sequence, as in predict_action.
        v=[lm.lm_head(lm.model.norm(self.prompt))[0,-1]]
        v.extend(lm.lm_head(lm.model.norm(x))[0,0] for x in self.x.split(1))
        logits=torch.stack(v).cpu().float()
        require(torch.isfinite(logits).all(),'invalid logits')
        path=()
        while path in self.index and len(path)<7:
            path=path+(int(logits[self.index[path]].argmax()),)
        print('greedy walk',self.name,path,'old',self.row['token_ids'],flush=True)
        torch.save(dict(nodes=self.nodes,logits=logits.to(torch.bfloat16),n=self.n,
                        input_record={k:self.row[k] for k in ['tick','image_sha','input_ids_sha',
                            'pixel_tensor_sha','token_ids']}),where/f'{self.name}.pt')

@torch.no_grad()
def run(names,out,dev='mps',mug=True,expand=False):
    started=time.time()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    proc,cfg,mod,grid=prep()
    m=load_model(cfg,mod,'cpu')
    lm=m.language_model
    m.vision_backbone.to(dev)
    m.projector.to(dev)
    lm.model.embed_tokens.to(dev)
    panels=[]
    for name in names:
        w,row,inp=frame(proc,name,dev)
        z=m.projector(m.vision_backbone(inp['pixel_values']))
        panel=Panel(name,inp,row,z,m,dev,mug,expand)
        panels.append(panel)
        print('panel',name,len(panel.nodes),panel.n,time.time()-started,flush=True)
    m.vision_backbone.to('meta')
    m.projector.to('meta')
    lm.model.embed_tokens.to('meta')
    for i,block in enumerate(lm.model.layers):
        block.to(dev)
        for panel in panels:
            panel.evolve(block,out)
        if dev=='mps':
            torch.mps.synchronize()
            print('layer',i,round(time.time()-started,2),round(torch.mps.driver_allocated_memory()/1e9,2),flush=True)
        block.to('meta')
    lm.model.norm.to(dev)
    lm.lm_head.to(dev)
    for panel in panels:panel.finish(lm,out)
    print('seconds',time.time()-started)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--names',nargs='+',default=PICKS)
    ap.add_argument('--expand',action='store_true')
    ap.add_argument('--skip-mug',action='store_true')
    a=ap.parse_args()
    names=a.names
    if names==['others']:names=[w['world'][-6:] for w in read(RAW/'E1_FREEZE.json')['worlds'] if w['world'][-6:] not in PICKS]
    run(names,a.out,mug=not a.skip_mug,expand=a.expand)
