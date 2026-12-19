"""Conditional interventions on an OpenVLA prompt. No gradients on the model weights."""
import os,sys,time,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from prismatic.configuration_prismatic import OpenVLAConfig
from prismatic.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.processing_prismatic import PrismaticProcessor,PrismaticImageProcessor
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_grad_enabled(False)
torch.set_num_threads(2)
torch.manual_seed(701)
def save(f,obj):
 p=Path(f);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial')
 t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False));t.replace(p)
def read(f):return json.loads(Path(f).read_text())
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def fetch(row):
 p=Path('scenes',row['name']+'.npz')
 assert digest(p)==row['sha256']
 with np.load(p) as a:return a['x'],a['y']
def load():
 global m,lm,proc,dev
 dev='cuda'
 key='data/vla'
 assert Path('meta/vla.verified').is_file()
 cfg=OpenVLAConfig.from_pretrained(key)
 proc=PrismaticProcessor(image_processor=PrismaticImageProcessor.from_pretrained(key),tokenizer=AutoTokenizer.from_pretrained(key))
 m,info=OpenVLAForActionPrediction.from_pretrained(key,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',
           low_cpu_mem_usage=True,local_files_only=True,output_loading_info=True)
 assert not any(info.values()),info
 m.requires_grad_(False).eval().to(dev);lm=m.language_model
 from transformers.models.llama.modeling_llama import LlamaAttention,LlamaSdpaAttention
 # In 4.40.1 the nested auto-model can reselect SDPA during construction.
 # The SDPA class inherits the same projections and rotary embedding as the eager module.
 for l in lm.model.layers:
    if type(l.self_attn) is LlamaSdpaAttention:
        assert issubclass(LlamaSdpaAttention,LlamaAttention)
        l.self_attn.__class__=LlamaAttention
 lm.config._attn_implementation=lm.model.config._attn_implementation='eager'
 print(torch.__version__,torch.cuda.get_device_name(),type(lm.model.layers[0].self_attn),flush=True)
 assert len(lm.model.layers)==32 and type(lm.model.layers[0].self_attn).__name__=='LlamaAttention'
def prefill(im,task):
 prompt='In: What action should the robot take to '+task.lower()+'?\nOut:'
 batch=proc(prompt,Image.fromarray(im)).to(dev)
 tok=batch['input_ids']
 if tok[0,-1].item()!=29871:tok=torch.cat((tok,tok.new_tensor([[29871]])),dim=1)
 emb=m.get_input_embeddings()(tok)
 pix=m.projector(m.vision_backbone(batch['pixel_values']))
 assert pix.shape[1]==256
 out=lm(inputs_embeds=torch.cat((emb[:,:1],pix,emb[:,1:]),1),use_cache=True,return_dict=True)
 return (out.past_key_values,out.logits[0,-1],tok.tolist()[0])
def layer(j,x,pair,att=False):
 k,v=pair
 b,n=x.shape[:2];s=k.size(2)
 c=DynamicCache();c.key_cache=[None]*j+[k.expand(b,-1,-1,-1)];c.value_cache=[None]*j+[v.expand(b,-1,-1,-1)]
 pos=torch.arange(s,s+n,device=x.device)
 mask=(torch.arange(s+n,device=x.device)[None,:]>pos[:,None]).float()*torch.finfo(torch.float32).min
 out=lm.model.layers[j](x,attention_mask=mask[None,None],position_ids=pos[None],past_key_value=c,
                        cache_position=pos,output_attentions=att)
 return out if att else out[0]
def start(kv,seq):
 x=lm.model.embed_tokens(seq)
 for j,t in enumerate(kv[:-1]):x=layer(j,x,t)
 return x
def finish(h):return lm.lm_head(lm.model.norm(h))
def decode(kv,seq):return finish(layer(len(kv)-1,start(kv,seq),kv[-1]))
def trajectory(kv,root,n,seed,x0=None,greedy=False):
 gen=torch.Generator(device=root.device).manual_seed(seed)
 def take(z):
    if greedy:return z.argmax(-1,keepdim=True)
    return torch.multinomial(z.double().softmax(-1),1,generator=gen)
 seq=take(root.expand(n,-1)) if x0 is None else root.new_full((n,1),x0,dtype=torch.long)
 for _ in range(6):
    z=decode(kv,seq)[:,-1]
    seq=torch.cat((seq,take(z)),1)
 return seq
def grip(z):
 return torch.stack((z[...,:31809].logsumexp(-1),z[...,31809:].logsumexp(-1)),-1)
def logscore(z,seq):
 ll=z[:,:5].double().log_softmax(-1).gather(-1,seq[:,1:6,None]).squeeze(-1).sum(1)
 return ll+grip(z[:,5].double()).log_softmax(-1).gather(1,(seq[:,6:]>=31809).long()).squeeze(-1)
def dist(z,b=0):
 # arm, path, time, vocabulary
 def div(y):
    q=y.log_softmax(-1);p=q[b:b+1]
    return (p.exp()*(p-q)).sum(-1).clamp_min(0)
 k=div(z[:,:,:5].double()).sum(-1)+div(grip(z[:,:,5].double()))
 p=z[:,:,0].double().softmax(-1)
 tv=(p-p[b:b+1]).abs().sum(-1)/2
 return k,tv
def replicate(x,n):return x.expand(n,*x.shape[1:]).clone()
def evaluate(kv,seq,edit,arms,depth):
 n=len(seq);nd=len(kv)
 if depth=='all':
    x=lm.model.embed_tokens(seq).repeat(arms,1,1)
    first=0
 else:
    x=start(kv,seq).repeat(arms,1,1)
    first=nd-1
 for j in range(first,nd):
    pair=tuple(replicate(t,arms) for t in kv[j])
    edit(j,pair)
    x=layer(j,x,tuple(t.repeat_interleave(n,0) for t in pair))
 return finish(x).view(arms,n,6,-1)
def noise(row,states,paths,seed):
 a,b=states
 delta=torch.stack([(u[:,:,1:257]-v[:,:,1:257]).abs().amax() for t,s in zip(a[0],b[0]) for u,v in zip(t,s)]).view(-1,2)
 assert len(a[2])==len(b[2]) and delta.max()==0,delta
 regions=row['base']+[row['background'][:2]]
 gen=torch.Generator(device=dev).manual_seed(seed)
 eps=[]
 for j,t in enumerate(a[0]):
    e=[]
    for u in t:
        r=torch.randn(2,u.shape[1],2,u.shape[3],device=dev,generator=gen)
        e.append(.1*u[:,:,1:257].square().mean().sqrt()*r/r.square().mean((1,2,3),keepdim=True).sqrt())
    eps.append(e)
 ids=[torch.tensor(t,device=dev)+1 for t in regions]
 sign=torch.tensor([1.,-1.,1.,-1.],device=dev)[:,None,None,None]
 def edit(j,pair):
    for k,u in enumerate(pair):
        d=eps[j][k].repeat_interleave(2,0)*sign
        for c,ii in enumerate(ids):
            g=u[2+4*c:6+4*c];g[:,:,ii,:]+=d
 out=dict(max_abs=delta.tolist(),tokens=[v[2] for v in states],root_tv=float((a[1].double().softmax(0)-b[1].double().softmax(0)).abs().sum()/2))
 seq=torch.cat(paths)[:,:6]
 for depth in ('all','last'):
    vals=[]
    for kv,_,_ in states:
        z=evaluate(kv,seq,edit,14,depth)
        assert torch.equal(z[0],z[1])
        kl,tv=dist(z);vals.append(dict(kl=kl[2:].view(3,4,2,-1).mean(-1).tolist(),tv=tv[2:].view(3,4,2,-1).mean(-1).tolist()))
        del z
    out[depth]=vals
 return out
def transplant(row,src,dst,seed):
 a,z,_=src;b,_,_=dst
 assert src[2]==dst[2]
 n=a[0][0].shape[2]
 seq=trajectory(b,dst[1],8,seed,int(z.argmax()))
 ix=dict(target=np.array(row['target'])+1,background=np.array(row['background'])+1,random=np.array(row['random'])+1,
         text4=np.arange(n-4,n),text=np.arange(257,n),vision=np.arange(1,257),whole=np.arange(n))
 ix={k:torch.tensor(v,device=dev) for k,v in ix.items()}
 out=dict(paths=seq.tolist(),src_x=int(z.argmax()),dst_x=int(dst[1].argmax()),arms=['source','self','donor']+list(ix))
 for depth in ['all','last']:
    energy=[]
    def edit(j,pair):
        for side,t in enumerate(pair):
            u=b[j][side][0]
            t[1]=a[j][side][0]
            t[2]=u
            if depth=='last' and j<len(a)-1:continue
            for arm,h in enumerate(ix.values(),3):
                t[arm][:,h,:]=u[:,h,:]
            energy.append((t[3:]-t[:1]).square().sum((1,2,3)))
    # For last-only, the donor reference must still use all donor layers.
    # Use the same shape and batch positions for all three reference arms.
    if depth=='all':
        logits=evaluate(a,seq[:,:6],edit,len(out['arms']),'all')
        assert torch.equal(logits[2],logits[-1])
        ref=logits[2].clone();baseline=logits[0].clone()
    else:
        logits=evaluate(a,seq[:,:6],edit,len(out['arms']),'all')
        assert torch.equal(logits[2],ref) and torch.equal(logits[0],baseline)
    assert torch.equal(logits[0],logits[1])
    kl,tv=dist(logits,2)
    out[depth]=dict(kl=kl.mean(1).tolist(),tv=tv.mean(1).tolist(),energy=torch.stack(energy).sum(0).tolist(),base_diff=float((logits[0]-baseline).abs().max()))
    del logits
 return out
def paired(row,idx):
 x,y=fetch(row);c=row['choice']
 ab=[prefill(x,t) for t in row['instructions']]
 paths=[trajectory(k,z,8,80123+idx*100+i) for i,(k,z,_) in enumerate(ab)]
 comp=[]
 for (kv,_,_),p in zip(ab,paths):
    ref=lm(input_ids=p[:,:6],past_key_values=tuple(tuple(u.expand(len(p),-1,-1,-1) for u in t) for t in kv),use_cache=True).logits
    err=(ref-decode(kv,p[:,:6])).abs().max();assert err<1.e-4,err
    comp.append(float(err))
 out=dict(name=row['name'],sha=row['sha256'],paths=[p.tolist() for p in paths],native_check=comp,noise=noise(row,ab,paths,2213+idx))
 a=ab[c];b=prefill(y,row['instructions'][c])
 out['transplant']=[transplant(row,s,d,900012+idx*2+j) for j,(s,d) in enumerate([(a,b),(b,a)])]
 return out
def main():
 load()
 rows=read('scenes/manifest.json')['rows'];assert len(rows)==64
 for i,r in enumerate(rows):
    p=Path('results/pairs',r['name']+'.json')
    if p.exists():continue
    t=time.perf_counter();out=paired(r,i)
    save(p,out)
    print(i,r['name'],round(time.perf_counter()-t,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
if __name__=='__main__':main()
