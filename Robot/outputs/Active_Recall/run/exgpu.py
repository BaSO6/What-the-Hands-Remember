from engine_h import Engine
from reader import *
import sys
m=sys.argv[1];e=Engine(m)
d=Path('extension')/m;d.mkdir(exist_ok=True,parents=True)
Q=json.loads(Path('extension/questions.json').read_text())
run_bank(e,d/'roles.jsonl',[query_role(t,c,k)[0]for t in Q for c in EXT for k in range(4)],options('ABCD'))
run_bank(e,d/'field.jsonl',[field(t,j,k)[0]for t in Q for j in range(4)for k in range(6)],options('123456'))
print('DONE',flush=True)
