from pathlib import Path
import json
from format_m import infer,prompt
def experiment(e):
    import rep_design as d
    p=Path('mech/rep/test_'+e.name);p.mkdir(exist_ok=True)
    for labels in d.LABELS:
        for sg in [False,True]:
            file=p/(labels+('_solo' if sg else '')+'.jsonl')
            if file.exists():continue
            styles=['isolate','card','slot'] if sg else d.STYLES
            texts={prompt(w,f,labels,s)for w in d.words()for f in 'bt' for s in styles}
            groups={}
            for t in sorted(texts):groups.setdefault(len(e.t.encode(t,add_special_tokens=False)),[]).append(t)
            records=[]
            for n,ts in sorted(groups.items()):
                g=infer(e,ts,labels,1 if sg else 32)
                assert len({v['ntok']for v in g})==1
                records+=g
            assert len(texts)==len(records)
            with file.open('x')as fp:
                for v in records:fp.write(json.dumps(v)+'\n')
        print('TRANSFER',labels,len(records))
