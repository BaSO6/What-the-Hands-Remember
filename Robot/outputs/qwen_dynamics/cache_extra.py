import os,torch,json,hashlib,time
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer,AutoModel,AutoModelForCausalLM
from safetensors.torch import save_file
root=Path(__file__).resolve().parent
ws=Path(os.environ['WS'])
P=json.loads((root/'design/protocol.json').read_text()); D=json.loads((root/'design/facts_extra.json').read_text())
torch.set_num_threads(6)
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<22),b''):h.update(block)
    return h.hexdigest()
paths=[ws/P[k].split('/')[-1] for k in ('model','semantic')]
shas={p.name:{f.name:file_sha(f) for f in p.iterdir() if f.is_file()} for p in paths}
(root/'design/weights_extra_sha256.json').write_text(json.dumps(shas,indent=2))
torch.manual_seed(5)
llm,sem=paths
tok=AutoTokenizer.from_pretrained(llm,local_files_only=True)
codes=[tok.encode(' '+s,add_special_tokens=False) for s in P['colors']+P['icons']]
assert all(len(x)==1 for x in codes)
ids=torch.tensor([x[0] for x in codes])
print(ids.tolist(),flush=True)
m=AutoModelForCausalLM.from_pretrained(llm,local_files_only=True,attn_implementation='eager',torch_dtype=torch.float32).eval().requires_grad_(False)
proj=m.model.layers[-1].mlp.down_proj
device='cpu'
m=m.to(device)
start=time.time()
H=[]
def capture(mod,inputs,out):
    H.append(inputs[0].detach())
def capture2(mod,inputs,out):
    H.append(inputs[0].detach())
ha=proj.register_forward_hook(capture)
hb=m.model.norm.register_forward_hook(capture2)
values={'head':m.lm_head.weight[ids].cpu().contiguous(),'scale':m.model.norm.weight.detach().cpu().contiguous()}
allprompts=[]
spec={}
for name,rr in D.items():
    for k in (['train'] if name=='anchor' else ['teacher_N','teacher_C','train','probe','knowledge']):
        part=[text for r in rr for text in (r[k] if isinstance(r[k],list) else [r[k]])]
        spec[name+'_'+k]=(len(allprompts),len(part))
        allprompts+=part
# The 4 continuation states are gathered at the color; the state before color is identical by causality.
xs=[tok.encode(q,add_special_tokens=False)+[int(i)] for q in allprompts for i in ids[:4]]
assert all(tok.encode(q+' '+c,add_special_tokens=False)==xs[4*i+j] for i,q in enumerate(allprompts) for j,c in enumerate(P['colors']))
features=[torch.empty((len(xs),2,sz),dtype=torch.float32) for sz in (4864,896)]
ordr=sorted(range(len(xs)),key=lambda i:len(xs[i]))
print('prefixes',len(xs),'tokens',sum(map(len,xs)),'model',sum(p.numel() for p in m.parameters()),flush=True)
with torch.inference_mode():
    for i in range(0,len(xs),24):
        inds=ordr[i:i+24]
        toks=[xs[n] for n in inds];mx=max(map(len,toks))
        x=torch.tensor([t+[tok.pad_token_id]*(mx-len(t)) for t in toks],device=device)
        last=torch.tensor([len(t)-1 for t in toks],device=device)
        H.clear()
        m.model(x,use_cache=False)
        for j,z in enumerate(H):
            features[j][inds]=z[torch.arange(len(inds))[:,None],last[:,None]+torch.tensor([-1,0])].cpu()
        if i%240==0:print(i,'time',round(time.time()-start,1),flush=True)
    for name,(a,n) in spec.items():
        for f,suffix in zip(features,('x','h')):
            g=f[4*a:4*(a+n)].view(n,4,2,-1)
            values[name+'_'+suffix]=torch.cat([g[:,:1,0],g[:,:,1]],dim=1).contiguous()
    ha.remove();hb.remove()
    # Confirm equivalence against the complete transformer with a nonzero adapter, no outcome measurement.
    g=torch.Generator().manual_seed(877)
    A=torch.randn(4,4864,generator=g)*.008
    B=torch.randn(896,4,generator=g)*.002
    adapter=lambda x:2*(x@A.T)@B.T
    handle=proj.register_forward_hook(lambda mod,inp,out: out+adapter(inp[0]))
    mxerr=[]
    for ii in (0,len(xs)//2,len(xs)-1):
        hidden=m.model(torch.tensor([xs[ii]]),use_cache=False).last_hidden_state[0,-2:]
        direct=m.lm_head(hidden)[:,ids]
        h=features[1][ii]+adapter(features[0][ii])
        cached=m.model.norm(h)@values['head'].T
        mxerr.append(float(abs(direct-cached).max()))
    handle.remove()
    print('replay error',mxerr,flush=True)
    (root/'design/cache_extra_check.json').write_text(json.dumps(dict(max_errors=mxerr,params=sum(p.numel() for p in m.parameters()),ids=ids.tolist(),norm_eps=m.config.rms_norm_eps,training_prompts=2,probe_prompts=2,feature_dtype='float32',head_dtype='float64',device=device),indent=2))
del m
st=AutoTokenizer.from_pretrained(sem,local_files_only=True)
sm=AutoModel.from_pretrained(sem,local_files_only=True).eval().requires_grad_(False)
for name in ('new',):
    for k in ('semantic','question'):
        toks=st([r[k] for r in D[name]],padding=True,return_tensors='pt')
        with torch.inference_mode():
            v=sm(**toks).last_hidden_state
            values[name+'_'+k]=F.normalize((v*toks['attention_mask'][:,:,None]).sum(1),dim=1)
save_file(values,str(root/"features"/'cache_extra.safetensors'))
print('cached',time.time()-start)
