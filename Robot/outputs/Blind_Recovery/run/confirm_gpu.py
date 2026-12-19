from engine_h import Engine
from confirm_task import *
import sys
from extra import lr
e=Engine(sys.argv[1])
Q=Path('results/confirm')/e.name
Q.mkdir(exist_ok=True)
(Q/'environment.json').write_text(json.dumps(e.info))
M,L=info24()
run_bank(e,Q/'check.jsonl',[query(r,t)for t in L.values()for r in M],options('YN'))
run_bank(e,Q/'cal.jsonl',[query(r,reference(s)) for s in M for r in M],options('YN'))
run_bank(e,Q/'parse.jsonl',[field(t,j,k)[0]for t in L.values()for j in range(4)for k in range(6)],options('123456'))
lr(e,Q/'ll.jsonl',[(t,i)for i in range(24)for t in L.values()],describe)
print('FINAL',e.name,flush=True)
