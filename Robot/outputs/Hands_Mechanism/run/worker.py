"""Isolated offline study, one resident frozen backbone. Local jobs only."""
import sys,time,traceback,importlib,os,json
from pathlib import Path
from engine_h import Engine
nm=sys.argv[1];q=Path('mech')/nm;q.mkdir(exist_ok=True)
e=Engine(nm)
print('module types',type(e.m.model),type(e.m.model.language_model),len(e.m.model.language_model.layers))
(q/'info.json').write_text(json.dumps(e.info,indent=2))
last=time.time()
while time.time()-last<1500:
    if (q/'STOP').exists():break
    jobs=sorted(q.glob('*.todo'))
    if not jobs:time.sleep(2);continue
    p=jobs[0];f=p.with_suffix('.active');p.rename(f)
    try:
        job=json.loads(f.read_text());print(job)
        assert job['name'] in ('probe','patch','study','transfer','check')
        mod=importlib.import_module(job['name'])
        importlib.reload(mod).run(e,job)
        f.rename(p.with_suffix('.done'))
    except Exception:
        traceback.print_exc();f.rename(p.with_suffix('.err'))
    last=time.time()
