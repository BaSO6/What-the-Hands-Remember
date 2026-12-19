"""Stage S writes then seals, stage R chooses paired questions and reads. Scoring is separate."""
import sys,json,time,shutil,hashlib,random,os,itertools
from pathlib import Path
from stimuli import *
from PIL import Image
def lines(f):
    return [json.loads(x)for x in f.read_text().splitlines()] if f.exists()else []
def emit(f,rows):
    with f.open('a')as fp:
        for x in rows:fp.write(json.dumps(x,ensure_ascii=False)+'\n')
def save(f,d):f.write_text(json.dumps(d,indent=1,ensure_ascii=False)+'\n')
def hashfile(f):return digest(f.read_bytes())
def valid(s,n,cut):return not cut and len(s)<=n and s.strip() and all(32<=ord(c)<127 for c in s)
def facts(z,a):
    return ''.join(ident(v[0])+ident(v[1])for v in truth(z,a))
PRE=('The two cups have permanent ID labels A and B. The cups may swap places later. '
     'In the history image each numbered row is one round, with time from left to right. '
     'One frame marks one cup red and the other blue. Two frames show white lights. '
     'Only count the two green scans BETWEEN the white frames. Ignore green lights outside this interval. ')
def write_prompt(a,c):
    n=128 if a=='long' else 16
    p=PRE+('Some rounds are unavailable. 'if a in ('recent','uniform')else '')+(
    'A later request can refer to any round by its color marking or scan order. '
    'Write a compact record for a fresh reader that will see only this record, the new layout and the request. '
    f'Limit: at most {n} printable ASCII characters total. No line breaks. Return the record alone.')
    if c.get('prompt',0)>=1:p+=' Count every space and punctuation mark. Use cup IDs, never screen positions. Use abbreviations. Do not give a preamble.'
    if c.get('prompt',0)==2:p+=' Reading convention: an unbroken string of pairs in row order means the ID marked red, then the ID scanned first inside the interval. You can use this or a different format.'
    if a=='structured':p+=' Use exactly two letters per round: the ID marked red, then the ID scanned first inside the interval. Give just 16 consecutive A/B letters in row order.'
    return p
def read_prompt(z,a,c,s,q):
    mode=c.get('prompt',0)
    desc='The two cups A and B may have swapped sides. The last image is their current layout. '
    if a=='full':p=PRE+desc
    elif a=='current':p=desc+'There is no past record. '
    else:
        p=desc+('In each round one cup was marked red, the other blue. Each was scanned once in the interval between two white signals. ')
        if a in ('code','structured') or mode==2:
            p+='A 16-letter A/B record is eight pairs in round order. Each pair gives the red cup ID then the first cup scanned in the interval. Blue and second are their respective opposites. '
        p+='Past record: ['+s+']. '
        if a.startswith('rescue_'):
            key='red  ' if a=='rescue_B' else 'first'
            v=z['hist'][z['round']][int(a=='rescue_T')]
            p+=f'Confirmed in the requested round: {key} ID = {ident(v)}. '
    return p+q+' Output only L if the target is now on the left, R if on the right.'
def execute(c,m):
    if c.get('factor'):
        import factor_h,importlib
        importlib.reload(factor_h);return factor_h.run(c,m)
    if c.get('encoder'):
        import event_writer,importlib
        importlib.reload(event_writer);return event_writer.run(c,m)
    if c.get('language'):
        import language_h,importlib
        importlib.reload(language_h);return language_h.run(c,m)
    if c.get('probe'):
        import probe_h,importlib
        importlib.reload(probe_h);return probe_h.probe(c,m)
    root=Path('out')/c['name'];root.mkdir(exist_ok=True,parents=True)
    base=Path(c.get('source','panda/dev'));hold=bool(c.get('hold',False));style=c.get('style',0)
    states=dataset(base,c['n'],c['seed']); arms=c['arms'].split(',')
    pr=root/'protocol.json'
    if pr.exists():assert json.loads(pr.read_text())==c
    else:save(pr,c)
    save(root/'engine.json',m.info)
    for fname in ['engine_h.py','stimuli.py','execute_h.py','analysis_h.py','score_h.py']:
        f=Path(__file__).parent/fname
        if not f.exists():continue
        dest=root/fname
        if dest.exists():assert hashfile(dest)==hashfile(f),fname
        else:shutil.copyfile(f,dest)
    assert len({z['scene'] for z in states})==len(states)
    if not (root/'histories.jsonl').exists():emit(root/'histories.jsonl',states)
    wf=root/'writes.jsonl';wf.touch()
    written={(r['arm'],r['scene']):r for r in lines(wf)}
    def writer(a):
        n=128 if a=='long' else 16
        prompt=write_prompt(a,c)
        todo=[z for z in states if (a,z['scene'])not in written]
        while todo:
            block=todo[:c['wb']];todo=todo[len(block):]
            imgs=[render(z,a,style)for z in block]
            outputs=m.run([([im],prompt)for im in imgs],'write',c['wb'],n+4)
            for z,im,r in zip(block,imgs,outputs):
                bad=not valid(r['output'],n,r['cutoff'])
                msg='' if bad else r['output']
                data=dict(scene=z['scene'],arm=a,frame_hash=sha(im),prompt=prompt,cap=n,writer_invalid=int(bad),memory=msg,
                          seal=digest(msg.encode('ascii').ljust(n)),**r)
                written[a,z['scene']]=data
                emit(wf,[data])
    for a in ['short','long','recent','uniform','structured']:
        if a in arms or (a=='short' and any(b.startswith('rescue_') for b in arms)):writer(a)
    sealed=root/'seal.json'
    if not sealed.exists():
        save(sealed,dict(n=len(written),writes_sha256=hashfile(wf),histories_sha256=hashfile(root/'histories.jsonl'),timestamp=time.time()))
    reveal(states,c['query_seed'])
    # New counterfactual histories change exactly one relevant event, after the base write is fixed.
    for a in ['flip_B','flip_T']:
        if a in arms:writer(a)
    if not (root/'queries.jsonl').exists():emit(root/'queries.jsonl',[dict(scene=z['scene'],round=z['round']+1)for z in states])
    rf=root/'reads.jsonl';rf.touch()
    done={(r['scene'],r['arm'],r['target'],r['family'],r['template']) for r in lines(rf)}
    ordered=['full','current','code','short','long','structured','recent','uniform','rescue_B','rescue_T','flip_B','flip_T']
    assert set(arms)<=set(ordered)
    for a in ordered:
        if a not in arms:continue
        todo=[];meta=[]
        kind='full' if a=='full' else 'read'
        batch=c['fb'] if kind=='full' else c['rb']
        def flush():
            if not todo:return
            outcomes=m.run(todo,kind,batch)
            emit(rf,[dict(**x,**r)for x,r in zip(meta,outcomes)])
            todo.clear();meta.clear()
        for z in states:
            s=z['scene']; msg='';bad=0
            if a=='code':msg=facts(z,a)
            elif a not in ('current','full'):
                w=written['short' if a.startswith('rescue_')else a,s]
                msg=w['memory'];bad=w['writer_invalid']
            ims=[render(z,'current')]
            if a=='full':ims.insert(0,render(z,'all',style))
            hashes=[sha(im)for im in ims]
            items=list(itertools.product('LR','BT',range(3)))
            random.Random(stable('permutation',s)).shuffle(items)
            for d,f,i in items:
                if (s,a,d,f,i) in done:continue
                q=query(z,f,d,i,a,hold)
                txt=read_prompt(z,a,c,msg,q)
                meta.append(dict(scene=s,arm=a,round=z['round']+1,physical_id=z['physical_id'],target=d,family=f,
                    template=i,writer_invalid=bad,prompt=txt,question=q,frame_hashes=hashes))
                todo.append((ims,txt))
                if len(todo)>=batch:flush()
        flush();print('ARM COMPLETE',a,flush=True)
    expected=len(states)*len(arms)*12
    assert len(lines(rf))==expected
    import torch
    save(root/'closed.json',dict(reads=expected,read_sha256=hashfile(rf),write_sha256=hashfile(wf),
         cfg_sha256=hashfile(pr),peakGB=torch.cuda.max_memory_allocated()/1e9,finished=time.time()))
