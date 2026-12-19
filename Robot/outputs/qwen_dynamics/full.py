"""Independent, live FP32 full-Transformer train + readout, no feature reuse on student.
Usage: python full.py /path/to/Qwen2.5-0.5B-Instruct"""
from common import *
from transformers import AutoTokenizer,AutoModelForCausalLM
start=time.time()
pan=data('C')
k=0;seed=7219
d=Design(pan,k,1)
torch.set_num_threads(5)
torch.use_deterministic_algorithms(False)
t=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
torch.set_default_dtype(torch.float32)
m=AutoModelForCausalLM.from_pretrained(sys.argv[1],local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False)
ids=read('design/cache_check.json')['ids']
def forward(text,ab):
    # Each sequence ends with one color. The penultimate state scores color, the final state icon.
    seq=[t.encode(q,add_special_tokens=False) for q in text];mx=max(map(len,seq))
    toks=torch.tensor([r+[t.pad_token_id]*(mx-len(r)) for r in seq])
    hi=torch.tensor([len(r)-1 for r in seq])
    a,b=ab
    handle=m.model.layers[-1].mlp.down_proj.register_forward_hook(lambda layer,inputs,out:out+2*((inputs[0]@a.T)@b.T))
    try:
        hidden=m.model(toks,use_cache=False).last_hidden_state[torch.arange(len(seq))[:,None],hi[:,None]+torch.tensor([-1,0])]
    finally:handle.remove()
    return m.lm_head(hidden)[:,:,ids].double()
def learn(p,rot):
    torch.set_default_dtype(torch.float64)
    a,b=init(seed)
    if rot:a=h4()@a
    torch.set_default_dtype(torch.float32)
    ab=[v.detach().float().requires_grad_(True) for v in (a,b)]
    opt=torch.optim.AdamW(ab,lr=lr,betas=(b1,b2),eps=eps,weight_decay=wd,foreach=False,fused=False)
    text=[q+' '+color for r in [pan.facts[k],D['anchor'][k//4]] for q in r['train'] for color in P['colors']]
    for s in range(16):
        opt.zero_grad(set_to_none=True)
        z=forward(text,ab).view(2,2,4,2,8)
        ce=-.5*((z[:,:,:,0,:4].log_softmax(-1).diagonal(dim1=2,dim2=3)[:,:,:,None]+z[:,:,:,1,4:].log_softmax(-1))*p[:,None]).sum((-1,-2)).mean()
        ce.backward()
        opt.step()
    return [w.detach() for w in ab]
@torch.no_grad()
def measure_full(ab):
    text=[q+' '+P['colors'][r['code']//4] for r in pan.facts for q in r['probe']]
    text+=[q+' '+c for ctl in D['control'] for q in ctl['probe'] for c in P['colors']]
    z=torch.cat([forward(text[i:i+16],ab) for i in range(0,len(text),16)])
    raw=contrast(z[:64,0,:4]).reshape(32,2,4).mean(1)[pan.n,pan.labels//4]
    raw+=contrast(z[:64,1,4:]).reshape(32,2,4).mean(1)[pan.n,pan.labels%4]
    ctl=z[64:].reshape(-1,4,2,8).mean(0)
    ref=contrast(ctl[0,0,:4])[pan.labels//4]+contrast(ctl[:,1,4:])[pan.labels//4,pan.labels%4]
    return ((raw-ref)/2).numpy()
rows=[]
for rot in [0,1]:
    vals=[]
    for p in [d.p0,d.p1]:
        vals.append(measure_full(learn(p,rot)))
        print('arm',rot,time.time()-start,flush=True)
    live=vals[1]-vals[0]
    cached=pd.read_csv(RES/'optimizer_C.csv').query('opt=="adam" and rot==@rot and k==0 and seed==7219 and cycle==0').sort_values('j').adjusted.to_numpy()
    rows.append(frame('C',seed,k,rot=rot,live=live,cached=cached,abs_error=np.abs(live-cached)))
df=pd.concat(rows);df.to_csv(RES/'full.csv',index=False)
print(df.groupby('rot').abs_error.agg(['mean','max']))
