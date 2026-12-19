"""Native E1 greedy replay on local hardware, capture the LM prefill and logits."""
from native import *

@torch.no_grad()
def greedy(model,inputs,grid):
    events=[]
    def hook(m,a,k,o):
        n=len(events)
        if n:
            require(k['input_ids'].item()==int(events[-1][0].argmax()),'wrong suffix')
        events.append((o.logits[0,-1].cpu().float(),o.past_key_values if not n else None))
    h=model.language_model.register_forward_hook(hook,with_kwargs=True)
    try:
        action=model.predict_action(**inputs,unnorm_key='libero_10',do_sample=False)
    finally:h.remove()
    logits=torch.stack([row[0] for row in events])
    ids=logits.argmax(1)
    require(logits.shape==(7,32064) and torch.isfinite(logits).all(),'unexpected LM path')
    require(np.array_equal(action,grid.decode(ids.tolist())[0]),'decode mismatch')
    kv=events[0][1]
    require(len(kv)==32 and kv[0][0].shape[-2]==inputs.input_ids.shape[-1]+256+int(inputs.input_ids[0,-1].item()!=29871),'prefill')
    return ids.tolist(),logits,kv

@torch.no_grad()
def forced(lm,kv,prefixes,device,extract=()):
    data=torch.tensor(prefixes,dtype=torch.long,device=device)
    b,n=data.shape
    past=tuple(tuple(t.expand(b,-1,-1,-1) for t in pair) for pair in kv)
    res=lm(input_ids=data,past_key_values=past,use_cache=True,return_dict=True,output_hidden_states=bool(extract))
    state={}
    if extract:
        for layer in extract:
            state[layer]=(res.hidden_states[layer].cpu(),
                 tuple(t[:,:,-n:].contiguous().cpu() for t in res.past_key_values[layer]))
    return res.logits.cpu().double(),state

@torch.no_grad()
def serial(lm,kv,seq,device):
    values=[]
    for t in seq:
        y=lm(input_ids=torch.tensor([[int(t)]],device=device),past_key_values=kv,use_cache=True,return_dict=True)
        kv=y.past_key_values
        values.append(y.logits[0,-1].cpu().double())
    return torch.stack(values)

if __name__=='__main__':
    torch.set_num_threads(4)
    dev=sys.argv[1]
    processor,cfg,mod,grid=prep()
    world,row,inputs=frame(processor,'26_t06',dev)
    start=time.time()
    m=load_model(cfg,mod,dev)
    print('loaded',time.time()-start,flush=True)
    ids,logits,kv=greedy(m,inputs,grid)
    print('greedy',ids,row['token_ids'],logits.topk(2).values,time.time()-start,flush=True)
    seqs=[ids[:6]]+[r['token_ids'][:6] for r in design('26_t06')[1:5]]
    z,state=forced(m.language_model,kv,seqs,dev,(15,23,31))
    print('batch greedy diff', (z[0]-logits[1:]).abs().max().item(),z.argmax(-1),time.time()-start,flush=True)
    print('serial greedy diff',(serial(m.language_model,kv,ids[:6],dev)-logits[1:]).abs().max().item(),time.time()-start,flush=True)
    if dev=='mps':print(torch.mps.current_allocated_memory(),torch.mps.driver_allocated_memory())
