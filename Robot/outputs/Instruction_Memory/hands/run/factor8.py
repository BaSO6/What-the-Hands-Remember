"""Read both factors together, reverse output order, or use two calls. Exhaust all eight-flash sensor words.
Only the first generated token is used. A legal literal takes priority over alternative logits.
"""
import sys,json,hashlib,itertools
from pathlib import Path
from event_writer import domain
from variants import move,trim
from execute_h import emit,save
def prompts(s,a):
    red,seq=s.split()
    chunks=seq[5:].split('|')
    expanded=red+'. Green flashes: '+' / WHITE / '.join(', '.join(v)for v in chunks)+'.'
    spec='the ID of the cup marked red'
    t='the first cup ID between the two white signals'
    if a in ('bt','tb'):
        x,y=(spec,t) if a=='bt' else (t,spec)
        return f'{expanded}\nReturn two letters. Letter 1: {x}. Letter 2: {y}. No explanation. Answer AA, AB, BA or BB.'
    if a=='b':return f'{expanded}\nWhich ID was marked red? Reply with only A or B.'
    if a=='t':return f'{expanded}\nWhich cup is the FIRST green flash after the first WHITE signal? Reply with only A or B.'
    if a=='iso_b':return f'{red}. Which ID was marked red? Reply with only A or B.'
    if a=='iso_t':return f'{expanded.split(". ",1)[1]}\nWhich cup is the FIRST green flash after the first WHITE signal? Reply with only A or B.'
    if a=='segment':return f'The unfiltered scan is {seq[5:]}. In the window: {chunks[1][0]}, {chunks[1][1]}. Which ID occurs first inside the window? Reply with only A or B.'
    raise ValueError(a)
def run(c,m):
    out=Path('out')/c['name'];out.mkdir(exist_ok=False,parents=True)
    save(out/'protocol.json',c);save(out/'engine.json',m.info)
    cases=[move(x,''.join(extra),k)for x in domain() for extra in itertools.product('AB',repeat=3) for k in range(4)]
    assert len(cases)==1024
    words=sorted(set(cases)|{trim(x)for x in cases});decision={}
    if c.get("sixth"):words=sorted({w+extra for w in words for extra in "AB"})
    for a in ('b','t'):
        opts=['AA','AB','BA','BB']if len(a)==2 else ['A','B',' A',' B']
        ids=[m.t.encode(o,add_special_tokens=False)for o in opts]
        if len(a)==2 and any(len(x)!=1 for x in ids):
            print('No atomic two-letter support',a,ids);continue
        old=m.ids
        q=sorted(set(prompts(w,a)for w in words))
        try:
            m.ids=[x[-1] for x in ids]
            ans=m.run([([],text)for text in q],'read',c['rb'])
        finally:m.ids=old
        bank=dict(zip(q,ans))
        for word in words:
            text=prompts(word,a)
            r=bank[text];vv=r['output'].strip()
            actual=vv if vv in opts else opts[max(range(4),key=lambda j:r['lr_logits'][j])].strip()
            decision[word,a]=actual
            emit(out/'factor.jsonl',[dict(input=word,version=a,prompt=text,options=opts,option_ids=ids,selected=actual,**r)])
    for variant in ['two']:
        rows=[]
        for w in words:
            if variant in ('bt','tb'):
                if (w,variant)not in decision:break
                pred=decision[w,variant][::1 if variant=='bt'else -1]
            elif variant=='two':pred=decision[w,'b']+decision[w,'t']
            elif variant=='iso':pred=decision[w,'iso_b']+decision[w,'iso_t']
            else:pred=decision[w,'iso_b']+decision[w,'segment']
            rows.append(dict(input=w,pair=pred,variant=variant))
        if rows:
            emit(out/(variant+'.jsonl'),rows);print('complete',variant,len(rows))

if __name__=='__main__':
    from engine_h import Engine
    nm=sys.argv[1]
    run(dict(name='position/'+nm[0]+'factor',rb=32,greens=8),Engine(nm))
