from signal_model import *
import torch
@torch.inference_mode()
def evidence(e,items,batch,pfx):
    # Equal length tail per instruction across all eight hypotheses. No label text available.
    ids=[e.t.encode(pfx(i),add_special_tokens=False)for t,i in items]
    tails=[e.t.encode(' '+t,add_special_tokens=False)for t,i in items]
    bos=[e.t.bos_token_id] if e.t.bos_token_id is not None else []
    inp=[bos+x+y[:-1]for x,y in zip(ids,tails)]
    L=max(map(len,inp));T=max(map(len,tails))
    ix=lambda a:torch.tensor(a,device='cuda',dtype=torch.long)
    ins=ix([[e.t.pad_token_id]*(L-len(x))+x for x in inp])
    mask=ix([[0]*(L-len(x))+[1]*len(x)for x in inp])
    tar=ix([[-100]*(T-len(y))+y for y in tails])
    out=e.m(input_ids=ins,attention_mask=mask,logits_to_keep=T,use_cache=False)
    z=out.logits[:,-T:,:]
    ll=-torch.nn.functional.cross_entropy(z.float().reshape(-1,z.size(-1)),tar.flatten(),reduction='none').view(len(items),T)
    vals=ll.cpu().tolist()
    assert all(np.isfinite(y).all()for y in vals)
    return [dict(q=t,c=i,ntok=len(x),tokens=y,lp=v[-len(y):],score=sum(v),batch=len(items))for (t,i),x,y,v in zip(items,inp,tails,vals)]
def run(e,job):
    if job.get('new'):
        import newrules
        return newrules.collect(e,lr)
    q=Path('results')/e.name;ps=parsers(e.name)
    items=[(t,i) for t in [x['text']for x in tab('questions')] for i in shortlist(ps,t)]
    run_bank(e,q/'check.jsonl',[forward(i,t)for t,i in items],options('YN'))
    lr(e,q/'likelihood.jsonl',items,prefix)
def lr(e,path,items,pfx):
    import time,gc
    existing={(r['q'],r['c'])for r in map(json.loads,path.read_text().splitlines())} if path.exists()else set()
    rows=sorted(set(items)-existing,key=lambda x:(len(x[0]),x[0],x[1]))
    batch=16
    with path.open('a')as f:
        while rows:
            st=time.time()
            try:
                y=evidence(e,rows[:batch],batch,pfx)
            except torch.cuda.OutOfMemoryError:
                if batch==1:raise
                batch//=2;gc.collect();torch.cuda.empty_cache();continue
            for a in y:
                a['sec_per_item']=round((time.time()-st)/len(y),7)
                f.write(json.dumps(a)+'\n')
            f.flush();rows=rows[len(y):]
            print('progress',path,len(items)-len(rows),len(items),flush=True)
    print('recorded',path,sha(path))
