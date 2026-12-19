from pathlib import Path
import hashlib,json,sys
from seal import stream,sha
from language import infer,perm
from control import *
import numpy as np
def compute(m):
    raw,fit,post=infer(m)
    z,means=build(m)
    A=np.array([[PERMS.index(perm(w,r))for r in fit] for w,o in stream(Path('tables/memory.bin'))],dtype=np.int8)
    prob=np.bincount(A[:64].ravel(),minlength=6)/A[:64].size
    def cost(name,t):return sum(p*means[(False,j,t,name)]for j,p in enumerate(prob))
    scores={name:[float(cost(name,t))for t in range(4)] for name in SIMPLE+['llm0','llm1','llm2','ours']}
    choice={k:[min(names,key=lambda n:scores[n][t])for t in range(4)] for k,names in [('llm',['llm0','llm1','llm2']),('simple',SIMPLE)]}
    for title,names in choice.items():
        for t,name in enumerate(names):
            for j in range(6):
                d=z[f'0-{j}-{t}'];d[title]=d[name]
    return dict(raw=raw.tolist(),fit=fit.tolist(),table=z,dev=scores,choice=choice)
if __name__=='__main__':
    check='--verify'in sys.argv
    paths=[Path('certificate/myopic.py'),*Path('tables').glob('*'),Path('PROTOCOL.md'),Path('phys/bank.lock'),Path('results/vision.npz')]
    paths.extend(Path('run')/(s+'.py')for s in ['design','control','prompts','reader','language','bank','seal','perception','commit','jobs','rgb','render'])
    for m in ['gemma','qwen']:
        d=compute(m);f=Path('results')/m/'frozen.json'
        if check:assert d==json.loads(f.read_text())
        else:
            with f.open('x') as out:json.dump(d,out,sort_keys=True,separators=(',',':'))
        print(m,d['choice'],d['dev'])
        paths.extend([f,f.parent/'roles.jsonl',f.parent/'plan.jsonl'])
    lock=Path('decision.lock')
    r={str(p):sha(p)for p in paths}
    if check:assert r==json.loads(lock.read_text())
    else:
        with lock.open('x') as out:json.dump(r,out,sort_keys=True,indent=1)
    print(sha(lock))
