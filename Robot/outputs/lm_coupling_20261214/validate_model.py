"""Full transformer replay. Two prespecified indices 0 and 16, all targets, both seeds, both arms."""
from core import *
from transformers import AutoTokenizer,AutoModelForCausalLM
import pandas as pd
torch.set_num_threads(5)
torch.set_default_dtype(torch.float32)
torch.use_deterministic_algorithms(False)
llm=W/P['model'].split('/')[-1]
t=AutoTokenizer.from_pretrained(llm,local_files_only=True)
m=AutoModelForCausalLM.from_pretrained(llm,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False)
ids=read('design/cache_check.json')['ids']
D.update(read('design/facts_extra.json'))
out=[]
@torch.inference_mode()
def full_replay(split,a,b):
    seq=[t.encode(q+' '+P['colors'][r['code']//4],add_special_tokens=False) for r in D[split] for q in r['probe']]
    handle=m.model.layers[-1].mlp.down_proj.register_forward_hook(lambda layer,inputs,out:out+2*((inputs[0]@a.T)@b.T))
    parts=[]
    for off in range(0,len(seq),16):
        rows=seq[off:off+16];mx=max(map(len,rows))
        toks=torch.tensor([r+[t.pad_token_id]*(mx-len(r)) for r in rows])
        hi=torch.tensor([len(r)-1 for r in rows])
        h=m.model(toks,use_cache=False).last_hidden_state[torch.arange(len(rows))[:,None],hi[:,None]+torch.tensor([-1,0])]
        # Full vocabulary head followed by evaluation at the fixed alternatives.
        z=m.lm_head(h)[:,:,ids].double()
        parts.append(torch.stack((z[:,0,:4],z[:,1,4:]),1))
    handle.remove()
    zz=torch.cat(parts)
    label=torch.tensor([[r['code']//4,r['code']%4] for r in D[split] for _ in range(2)])
    return contrast(zz).gather(2,label[:,:,None]).reshape(32,2,2).mean((1,2)).numpy()
for split,bal in [('test',0),('new',0),('new',1)]:
    prefix='' if split=='test' else 'extra_'
    a=load_file(str(RES/f'{prefix}adapters_{split}.safetensors'))
    data=pd.read_csv(RES/f'{prefix}observed_{split}.csv')
    df=data.query('step==16 and dose==1 and measure=="raw"') if split=='test' else data.query('bal==@bal and measure=="raw"')
    for seed in P['seeds']:
        for i in (0,16):
            cols=[]
            for arm in ('N','C'):
                key=f'{seed}_{i}_{arm}_' if split=='test' else f'{seed}_{bal}_{i}_{arm}_'
                cols.append(full_replay(split,a[key+'A'].float(),a[key+'B'].float()))
            y=df.loc[(df.seed==seed)&(df.k==i)].sort_values('j').y.to_numpy()
            delta=cols[1]-cols[0]
            for j in range(32):out.append(dict(panel=split,balanced=bal,seed=seed,k=i,j=j,cache=y[j],full=delta[j],error=abs(y[j]-delta[j])))
    print(split,bal,len(out),max(r['error'] for r in out),flush=True)
rowsfile('results/full_model_replay.csv',out)
