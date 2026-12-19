from memory import R,load,read,check,SHA
from pathlib import Path
import json, sys,time,os
from PIL import Image
from functools import lru_cache
import torch
def mk(im):
    if im.width==9*192:
        a=Image.new('RGB',(576,324))
        for i in range(3):a.paste(im.crop((i*576,0,(i+1)*576,108)),(0,i*108))
        return a
    return im
@lru_cache(maxsize=12)
def imgs(g,m):
    pics,_,_=load(g,'tail' if m in ('last','null')else m)
    return [mk(p)if m not in ('last','null')or (m=='last' and i==3)else Image.new('RGB',p.size,(127,127,127)) for i,p in enumerate(pics)]
P='Four interrupted robot jobs were recorded. Each labeled image is the history of one job, read left to right then top to bottom in time. Gray placeholders contain no evidence. The requested task may not have been completed yet. '
D1='Which record should be resumed? Compare the requested objects, initial and final locations, motion direction, and manipulator interaction across all four records. A visible object alone is not enough. Decide from the best matching evidence. Return only its letter A, B, C or D.'
D2='Identify the most likely demonstration for the request. Check the verb, what the gripper approached, the change between frames, and where the item was heading. Exclude reversed or unrelated actions. Which job was the human describing? Output a single letter A, B, C or D.'
I='This image shows a robot job before an interruption. Read its frames left to right then top to bottom. Could a human watching this particular job have written the following instruction? Judge agreement of manipulated object, action, motion and destination. Allow for an unfinished action. Answer only Yes or No. '
@torch.inference_mode()
def call(e,batch,classes,cap):
    msgs=[]
    for key,pics,text in batch:
        body=[]
        for i,pic in enumerate(pics):
            if len(pics)>1:body.append(dict(type='text',text='Record '+chr(i+65)+'\n'))
            body.append(dict(type='image',image=pic))
        body.append(dict(type='text',text=text))
        msgs.append([dict(role='user',content=body)])
    kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
    if e.q:kw.update(reasoning_effort='off',padding=True)
    else:kw.update(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':cap}})
    x=e.p.apply_chat_template(msgs,**kw)
    x={k:v.to(device='cuda',dtype=torch.bfloat16 if torch.is_floating_point(v)else v.dtype)for k,v in x.items()}
    assert 'pixel_values'in x
    a=e.m(**x,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
    assert torch.isfinite(a).all()
    scores=torch.stack([a[:,v].amax(1) for v in classes],1).tolist()
    tops=[e.t.decode([j],skip_special_tokens=False)for j in a.argmax(1).tolist()]
    return [dict(id=t[0],scores=s,top=o,tokens=n) for t,s,o,n in zip(batch,scores,tops,x['attention_mask'].sum(1).tolist())]
def jobs(m,name,neutral,qs):
    for g,rows in enumerate(qs):
        ps=imgs(g,m)
        for h,q in ([(8,'[task unspecified]')] if neutral else list(enumerate(sum(rows,[])))):
            for j in range(4):
                if name=='I':
                    yield [m,name,g,h,j],[ps[j]],I+'\nInstruction: '+q
                else:
                    yield [m,name,g,h,j],ps[j:]+ps[:j],P+'\nRequest: '+q+'\n'+(D1 if name=='D' else D2)
def run(e,m,phase,qs,ids):
    od=R/'logits';od.mkdir(exist_ok=True)
    if phase=='p0':blocks=[(x,'D',False)for x in ['rich','last','tail','null']]
    elif phase=='p2':blocks=[(x,n,v) for x in ['U','L','W'] for n in ('D','F','I') for v in ([False]if n=='F'else[False,True])]
    else:raise ValueError
    f=od/f'{phase}_{m}.jsonl'
    done=set(tuple(json.loads(line)['id'])for line in f.read_text().splitlines())if f.exists()else set()
    want=set()
    start=time.time()
    with f.open('a')as z:
        for method,n,neutral in blocks:
            todo=[]
            bs=6 if method=='rich' else (16 if n=='I' else 10)
            def submit(b):
                nonlocal bs
                try:
                    a=call(e,b,ids[n],280 if method=='rich'else 140)
                except Exception as exc:
                    if 'out of memory' not in str(exc).lower() or len(b)<2:raise
                    bs=max(1,len(b)//2)
                    torch.cuda.empty_cache()
                    submit(b[:bs]);submit(b[bs:]);return
                for r in a:
                    z.write(json.dumps(r)+'\n');done.add(tuple(r['id']))
                z.flush()
                if len(done)%100<bs or len(done)<=bs:print(phase,method,n,len(done),round(time.time()-start,1),a[0]['tokens'],flush=True)
            for item in jobs(method,n,neutral,qs):
                key=tuple(item[0]);assert key not in want;want.add(key)
                if key in done:continue
                todo.append(item)
                if len(todo)>=bs:submit(todo);todo=[]
            if todo:submit(todo)
            print('block',method,n,neutral,len(done),round(time.time()-start,1),flush=True)
    assert done==want
    print('FINISHED',phase,m,len(done),SHA(f),flush=True)
if __name__=='__main__':
    for name in ['payload.lock','release.lock','inference.lock']:check(R/name)
    from engine_h import Engine
    m=sys.argv[1];qs=read(R/'questions.json');e=Engine(m)
    def tokens(lab):
        choices=[[j[0] for y in (v,' '+v)for j in [e.t.encode(y,add_special_tokens=False)]if len(j)==1]for v in lab]
        assert all(choices)
        return choices
    ids=dict(D=tokens('ABCD'),F=tokens('ABCD'),I=tokens(('Yes','No')))
    (R/'logs'/(m+'_engine.json')).write_text(json.dumps(dict(model=e.info,ids=ids)))
    for stage in sys.argv[2:]:
        if stage=='wait':
            for _ in range(1200):
                if (R/'p1.lock').exists():break
                time.sleep(1)
            if not (R/'p1.lock').exists():break
            stage='p2'
        if stage=='p2':check(R/'p1.lock')
        run(e,m,stage,qs,ids)
