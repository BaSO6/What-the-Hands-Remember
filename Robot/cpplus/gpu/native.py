"""Isolated DEV31. The only accepted source here is an actual attention cache
verified against the model's returned KV and the corresponding decoder inputs.
Never marks offline extraction as closed-loop native acceptance."""
from vla_replay import *
import inspect,hashlib,shutil
LAYERS=(15,23) # zero based decoder indices, as in the historical DEV adapter
def copy(t):return None if t is None else t.detach().clone()
def kwargs_of(module,args,kw):
    return inspect.signature(module.forward).bind_partial(*args,**kw).arguments
def pair(cache,idx):
    if hasattr(cache,'key_cache'):k,v=cache.key_cache[idx],cache.value_cache[idx]
    elif isinstance(cache,(tuple,list)) and len(cache)==2 and torch.is_tensor(cache[0]):k,v=cache
    else:k,v=cache[idx][:2]
    assert k.shape==v.shape and k.ndim==4 and k.shape[0]==1
    return k,v
def cap(policy,frame,language,fn=None):
    model=policy.model;lm=model.language_model;dec=lm.model
    events={i:[] for i in LAYERS};embed=[];visual=[];calls=[];hs=[];hooks=[]
    def on(m,f):hooks.append(m.register_forward_hook(f,with_kwargs=True))
    def embedding(m,a,kw,o):
        ids=a[0] if a else kw['input']
        embed.append((copy(ids),copy(o)))
    def layer(i):
        def save(m,a,kw,out):
            args=kwargs_of(m,a,kw)
            k,v=pair(out[2],i)
            event=dict(pos=copy(args.get('position_ids')),mask=copy(args.get('attention_mask')),cache_pos=copy(args.get('cache_position')),k=copy(k),v=copy(v))
            assert event['pos'] is not None
            events[i].append(event)
        return save
    def output(m,a,kw,o):
        args=kwargs_of(m,a,kw);j=len(calls)
        h=dict(mask=copy(args.get('attention_mask')),ids=copy(args.get('input_ids')),emb=copy(args.get('inputs_embeds')),logits=copy(o.logits[:,-1]))
        for i in LAYERS:
            assert len(events[i])==j+1
            k,v=pair(o.past_key_values,i);ev=events[i][j]
            assert torch.equal(k,ev['k']) and torch.equal(v,ev['v'])
            if j:
                before=events[i][j-1]
                for t in ('k','v'):assert torch.equal(before[t],ev[t][:,:,:-1])
        calls.append(h)
    try:
        on(model.projector,lambda m,a,kw,o:visual.append(copy(o)))
        on(dec.embed_tokens,embedding)
        on(dec.norm,lambda m,a,kw,o:hs.append(copy(o)))
        for i in LAYERS:on(dec.layers[i].self_attn,layer(i))
        on(lm,output)
        pred=(fn or policy.predict)(frame,language)
    finally:
        for h in reversed(hooks):h.remove()
    assert len(visual)==1 and len(hs)==len(calls)==len(embed)==7
    tok,text=embed[0];vis=visual[0]
    assert vis.ndim==text.ndim==3 and tok.shape[1]==text.shape[1]
    assert torch.equal(torch.cat([text[:,:1],vis,text[:,1:]],1),calls[0]['emb'])
    start=vis.shape[1]+tok.shape[1]
    tokens=list(map(int,pred['tokens']));assert len(tokens)==7
    result={'prompt_ids':tok,'vision':vis,'generated':torch.tensor(tokens),'raw':torch.as_tensor(pred['raw']),'command':torch.as_tensor(pred['action']),'logits':torch.cat([v['logits'] for v in calls],0),'hidden':torch.cat(hs,dim=1),'visual_indices':torch.arange(1,1+vis.shape[1]),'text_indices':torch.tensor([0]+list(range(1+vis.shape[1],start))),'consumed_indices':torch.arange(start,start+6),'predictor_indices':torch.arange(start-1,start+6)}
    assert result['hidden'].shape[1]==start+6
    for j in range(7):
        if j:
            assert embed[j][0].numel()==1 and int(embed[j][0].item())==tokens[j-1]
            if calls[j]['ids'] is not None:assert torch.equal(calls[j]['ids'],embed[j][0])
            else:assert torch.equal(calls[j]['emb'],embed[j][1])
        assert int(calls[j]['logits'].argmax(-1).item())==tokens[j]
        result[f'lm_mask{j}']=calls[j]['mask']
        for i in LAYERS:
            v=events[i][j]
            assert v['k'].shape[-2]==start+j
            p=v['pos'].flatten();q=start if j==0 else 1
            assert len(p)==q and torch.equal(p,torch.arange(start+j-q,start+j,device=p.device))
            for key in ['pos','cache_pos','mask']:result[f'l{i}_{key}{j}']=v[key]
    for i in LAYERS:
        for k in ['k','v']:result[f'l{i}_{k}']=events[i][-1][k]
    # An implicit SDPA mask is explicitly stored as None. Never guess padded positions.
    for name,u in result.items():
        if u is not None and u.is_floating_point() and 'mask' not in name:assert bool(torch.isfinite(u).all())
    return pred,{k:(None if v is None else v.cpu().contiguous()) for k,v in result.items()}
def exact(x,y):
    assert set(x)==set(y)
    for key,u in x.items():
        v=y[key]
        assert (u is None and v is None) or (u is not None and v is not None and u.dtype==v.dtype and u.shape==v.shape and torch.equal(u,v)),key
def run(raw,out):
    assert __debug__
    out.mkdir(exist_ok=False);start=time.perf_counter();context={};n=0
    try:
        e=environment(raw,out);p=e.Policy();spec=source_check(raw)
        write(out/'origin.json',dict(layers_zero_based=LAYERS,assets=spec['assets'],source_hash=sha(Path(__file__)),model_revision=e.CFG['model_revision'],policy_source=sha(raw/'e0.py'),preprocessor=sha(raw/'e0_r2.py'),mask_none='implicit or absent as received',terminal_native=False))
        for w,folder,logs,images in entries(raw):
            lang=read(folder/'world.json')['language']
            for frame,row in zip(images,logs[-8:]):
                context=dict(world=w['world'],tick=row['tick'])
                assert e.array_hash(frame)==row['image_sha']
                off=p.predict(frame,lang);verify(off,row)
                on,a=cap(p,frame,lang);verify(on,row)
                repeat,b=cap(p,frame,lang);verify(repeat,row);exact(a,b)
                dst=out/(w['world']+'_'+str(row['tick'])+'.pt');assert not dst.exists()
                torch.save(a,dst)
                rec=dict(**context,file=dst.name,sha=sha(dst),bytes=dst.stat().st_size,input={k:row[k] for k in ['image_sha','pixel_tensor_sha','input_ids_sha','token_ids']},consumed_action_ids=list(row['token_ids'][:6]),last_generated_not_consumed=row['token_ids'][6],cache_length=int(a['l15_k'].shape[-2]),exact=True)
                with (out/'checks.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
                n+=1;del a,b
        assert n==320 and p.calls==960
        write(out/'receipt.json',dict(status='EXACT_REPLAY_ATTENTION_PATH',targets=n,calls=p.calls,seconds=time.perf_counter()-start,manifest_sha=sha(out/'checks.jsonl'),origin_sha=sha(out/'origin.json'),native_closed_loop=False,external_bank=True))
    except Exception:
        write(out/'incomplete.json',dict(status='UNVERIFIED',last=context,completed=n,error=traceback.format_exc()));raise
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
