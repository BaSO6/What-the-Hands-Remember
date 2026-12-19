"""Development-only decomposition of which step is failing. Supplied facts are oracle controls."""
from stimuli import *
from pathlib import Path
def probe(c,m):
    from execute_h import emit,save
    root=Path('out')/c['name'];root.mkdir(parents=True,exist_ok=False)
    st=dataset('panda/dev',c['n'],c['seed']);reveal(st,c['query_seed'])
    save(root/'config.json',c)
    for a in c['arms'].split(','):
        task=[];meta=[]
        for z in st:
            im=render(z,'current')
            j=z['round'];b,t=z['hist'][j][:2];end=z['end']
            h=render(z,'all',2)
            for f in 'BT':
                for d in 'LR':
                    for i in range(3):
                        q=query(z,f,d,i,'',False)
                        key=ident('LR'.index(d)^end)
                        label=f'Left cup = {ident(end)}. Right cup = {ident(1-end)}.'
                        fact=f'Red: {ident(b)}, Blue: {ident(1-b)}. In the scan interval, first: {ident(t)}, second: {ident(1-t)}.'
                        prefix='Answer the multiple-choice question. Do not explain.\n'
                        txt=prefix+label+'\n'+fact+'\n'+q+'\nWhich side? L or R? Return just one letter.'
                        imgs=[im];target=d
                        if a=='now':txt='Which cup is labeled '+key+'? Answer with one letter, L for left or R for right.'
                        if a=='fact_img':txt=txt.replace(label,'')
                        if a=='fact_text':imgs=[]
                        if a=='id':
                            txt=prefix+fact+'\n'+q+'\nWhich cup ID? Answer only A or B.'
                            imgs=[];target=key
                        if a in ('strip','marked'):
                            imgs=[h.crop((0,96*j,1280,96*(j+1))).resize((1536,160))]
                            txt=prefix+label+'\nThis is the requested round. Read frames from left to right. Count only green flashes between white signals.\n'+q+'\nWhich side, L or R?'
                        if a=='marked':
                            imgs=[im]
                            txt=prefix+label+'\n'+f'The target has ID {key}. Which side, L or R?'
                        task.append((imgs,txt));meta.append(dict(scene=z['scene'],arm=a,family=f,template=i,target=target,prompt=txt))
        res=m.run(task,'read',c['rb'])
        output=[]
        for r,x in zip(meta,res):
            log=x['lr_logits'];a2='LR'[int(max(log[1::2])>max(log[::2]))]
            output.append(dict(**r,**x,correct=int(x['output'].strip()==r['target']),lr_correct=int(a2==r['target'])))
        emit(root/'probe.jsonl',output)
        print('PROBE',a,[(k,sum(r['correct']for r in output if r['family']==k),sum(r['lr_correct']for r in output if r['family']==k),len(output)//2)for k in 'BT'],flush=True)
