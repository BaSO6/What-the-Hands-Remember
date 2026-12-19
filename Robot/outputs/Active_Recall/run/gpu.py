from engine_h import Engine
from reader import *
import sys,time,os,traceback
m=sys.argv[1];e=Engine(m);p=Path('results')/m;p.mkdir(exist_ok=True)
(p/'environment.json').write_text(json.dumps(e.info))
collect(e)
(p/'decoded.json').write_text(json.dumps(read(m)))
print('LANGUAGE DONE',flush=True)
for _ in range(480):
    if Path('tables/prompt_plan.json').exists() and Path('run/prompt.py').exists():
        from prompt import gpu
        gpu(e);print('ALL DONE',flush=True);break
    time.sleep(2)
