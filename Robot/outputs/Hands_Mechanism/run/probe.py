from format_m import *
from pathlib import Path
import json
def run(e,job):
    out=Path('mech/results')/('probe_'+e.name+'.jsonl')
    texts=[prompt(x,f,'AB',k)for k in ['slot','clean','minimal','mask','raw','isolate','card','left','right']for x in sigs()for f in 'bt']
    data=infer(e,texts)
    with out.open('x')as fp:
        for v in data:fp.write(json.dumps(v)+'\n')
    print('probe done',len(data))
