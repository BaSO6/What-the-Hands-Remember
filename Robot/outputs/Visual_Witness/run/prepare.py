from pathlib import Path
import json,hashlib
from seal import encode
from design import *
def text(r,j):
    terms={0:'the first cup approached',2:'the last cup approached',3:'the cup with the least absolute error in Y',5:'the cup with the greatest absolute error in Y',6:'the cup with the shortest minimum 3D distance from gripper to grasp point',8:'the cup with the longest minimum 3D distance from gripper to grasp point'}
    p,q,u,v=r
    if (p+q+3*j)%2:p,q=q,p
    same=bool(((p//2+q//3+(u%3)//2)%2)^j)
    x,y,a,b=[terms[z]for z in (p,q,u if same else v,v if same else u)]
    if j==0:return f'Use the record of failed attempts. Did {x} and {y} refer to {"one and the same cup" if same else "two distinct cups"}? If yes, try {a} again. If no, try {b} instead.'
    return f'For the next attempt, retry {a} when {x} is {"the same cup as" if same else "a different cup from"} {y}. In every other case choose {b}.'
src=Path('phys/public.jsonl')
rows=[json.loads(a) for a in src.read_text().splitlines()]
assert [v['scene']for v in rows]==list(range(256))
out=Path('tables')
memo=b''.join(encode(r['history']) for r in rows)
(out/'memory.bin').write_bytes(memo)
rules=json.loads((out/'menu.json').read_text())
pairs=[(text(r,j),i,j)for i,r in enumerate(rules)for j in (0,1)]
import random
random.Random(40913).shuffle(pairs)
assert len(set(k for k,i,j in pairs))==48
for p in ['../Active_Recall/extension/questions.json','../Active_Recall/tables/questions.json']:
    if Path(p).exists():assert not (set(json.loads(Path(p).read_text()))&set(k for k,i,j in pairs))
(out/'questions.json').write_text(json.dumps([s for s,i,j in pairs],indent=1))
Path('key.json').write_text(json.dumps([(i,j)for s,i,j in pairs]))
for p in [out/'memory.bin',out/'questions.json',Path('key.json')]:print(p,hashlib.sha256(p.read_bytes()).hexdigest())
