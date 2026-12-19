"""Generate an input-deduplicated truth-table evaluation for a frozen per-round encoder.
No query is sent to the model. Both raw logits and unconstrained output are retained.
"""
import sys,itertools,torch,shutil
from pathlib import Path
from execute_h import save,emit
def task(text):
    return ('Encode ONE record into a pair of cup IDs. First copy the red cup. Next copy the first letter BETWEEN the two | delimiters in scan. Ignore letters outside the delimiters.\n'
     '1 = AA\n2 = AB\n3 = BA\n4 = BB\nRecord: '+text+'\nReply only with the digit for this pair.')
def domain():
    for r,a,b,x in itertools.product('AB',repeat=4):
        y='AB'[int(x=='A')]
        for seq in [a+'|'+x+y+'|'+x+b,a+x+'|'+y+x+'|'+b]:
            yield 'red='+r+' scan='+seq
def run(c,m):
    root=Path('out')/c['name'];root.mkdir(parents=True,exist_ok=False)
    save(root/'engine.json',m.info);save(root/'protocol.json',c)
    for name in ['language_h.py','event_writer.py','engine_h.py']:shutil.copyfile(Path(__file__).parent/name,root/name)
    words=sorted(set(domain()))
    if c.get('sixth'):words=sorted({w+extra for w in words for extra in 'AB'})
    assert len(words)==(64 if c.get('sixth') else 32)
    old=m.ids;digs=[m.t.encode(x,add_special_tokens=False) for x in '1234']
    assert all(len(x)==1 for x in digs)
    try:
        m.ids=[x[0]for x in digs]
        res=m.run([([],task(t))for t in words],'read',c['rb'])
    finally:m.ids=old
    rows=[]
    for s,r in zip(words,res):
        lg=r.pop('lr_logits')
        picked=max(range(4),key=lambda j:lg[j]);code=['AA','AB','BA','BB'][picked]
        rows.append(dict(input=s,prompt=task(s),pair=code,digits=digs,logits=lg,**r))
    emit(root/'encoder.jsonl',rows)
    print('encoder complete',len(words),flush=True)
if __name__=='__main__':
    from engine_h import Engine
    import json
    run(json.loads(sys.argv[2]),Engine(sys.argv[1]))
