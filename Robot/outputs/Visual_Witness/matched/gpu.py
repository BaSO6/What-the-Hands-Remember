from engine_h import Engine
from bank import *
import sys
m=sys.argv[1];p=Path('matched');e=Engine(m)
run_bank(e,p/(m+'.jsonl'),json.loads((p/(m+'.json')).read_text()),options('ABCDE'),batch=24)
print('COMPLETE',flush=True)
