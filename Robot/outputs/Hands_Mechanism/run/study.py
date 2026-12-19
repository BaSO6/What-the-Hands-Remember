import json,time
from pathlib import Path
from design import *
from format_m import infer
from language_h import classify
def run(e,job):
    p=Path('mech/results')/('test_'+e.name)
    p.mkdir(exist_ok=True)
    for labels in LABELS:
        file=p/(labels+'.jsonl')
        if file.exists():continue
        texts={prompt(w,f,labels,s)for w in words() for f in 'bt' for s in STYLES}
        # tokenize the complete conversation to ensure each batch has zero left padding
        groups={}
        for t in sorted(texts):groups.setdefault(len(e.t.encode(t,add_special_tokens=False)),[]).append(t)
        records=[]
        for n,ts in sorted(groups.items()):
            g=infer(e,ts,labels,32)
            assert len(set(v['ntok']for v in g))==1
            records+=g
        assert len(texts)==len(records)
        with file.open('x')as fp:
            for v in records:fp.write(json.dumps(v)+'\n')
        print('CONFIRM',labels,len(records))
    if not e.q:
        items={novel(j,r,i):dict(round=j+1,role=r,template=i,family='BT'[r//2])for j,r,i in itertools.product(range(8),range(4),range(3))}
        assert len(items)==96
        with (p/'lang.jsonl').open('x')as fp:
            for v in classify(e,items,3,32):fp.write(json.dumps(v)+'\n')
