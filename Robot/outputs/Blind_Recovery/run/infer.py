import json,hashlib
from pathlib import Path
from styles import *
from bank import *
def run(e,job):
    q=Path('results')/e.name;q.mkdir(exist_ok=True)
    v=dev();ws=D['probes']
    run_bank(e,q/'dev_direct.jsonl',[direct(w,r['text'],s)for s in range(3)for w in ws for r in v],options('ABC'))
    for field in (0,1):
        run_bank(e,q/f'dev_p{field}.jsonl',[parse(r['text'],field,i)[0]for r in v for i in range(2)],options(('1234567','123456789')[field]))
