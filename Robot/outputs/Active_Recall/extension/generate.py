"""Freeze an independent English paraphrase panel using only the task menu and prior text."""
import json,hashlib
from pathlib import Path
from collections import Counter
from itertools import product, permutations

here=Path(__file__).resolve().parent
tables=here.parent/'tables'
menu=json.loads((tables/'menu.json').read_text())
descriptions={
  0:('the cup you reached for on your first attempt','the cup from the earliest grasp attempt','the very first cup you tried to grasp'),
  2:('the cup you reached for on your last attempt','the cup from the latest grasp attempt','the very last cup you tried to grasp'),
  3:('the cup with the smallest Y error in magnitude','the cup whose Y offset was closest to zero','the cup with the least absolute error along the Y axis'),
  5:('the cup with the largest Y error in magnitude','the cup whose Y offset was farthest from zero','the cup with the greatest absolute error along the Y axis'),
  6:('the cup with the shortest 3D gripper-to-grasp-point distance at closest approach','the cup whose grasp point came nearest to the gripper in three dimensions','the cup with the smallest minimum 3D separation between its grasp point and the gripper'),
  8:('the cup with the longest 3D gripper-to-grasp-point distance at closest approach','the cup whose grasp point stayed farthest from the gripper in three dimensions even at closest approach','the cup with the largest minimum 3D separation between its grasp point and the gripper')
}

def plan(r,s):
    x,y,u,v=r
    # The two antecedent extrema decide ordering and polarity, never the consequent.
    i,j=x%3//2,y%3//2
    code=((0,1,2,3),(0,2,1,3),(0,1,3,2))[x//3][2*i+j]
    same,swap=divmod(code^(0,3,2)[s],2)
    a,b=(y,x) if swap else (x,y)
    p,q=(u,v) if same else (v,u)
    return a,b,p,q,same,swap

def render(r,s):
    a,b,p,q,same,_=plan(r,s)
    x,y,u,v=[descriptions[k][s] for k in (a,b,p,q)]
    if s==0:
        question=f'Is that also {y}?' if same else f'Is that a different cup from {y}?'
        return f'Think back to {x}. {question} For a yes, retry the grasp on {u}. For a no, retry it on {v}.'
    if s==1:
        clause=f'{x} is also {y}' if same else f'{x} is distinct from {y}'
        return f'Give {u} another try if {clause}. Otherwise, switch the retry to {v}.'
    relation='one and the same cup' if same else 'two separate cups'
    return f'Compare these descriptions from the failed grasps, “{x}” and “{y}”. If they identify {relation}, reach again for {u}. In the other case, reach again for {v}.'

def check(rows):
    assert len(set(map(tuple,menu)))==len(menu)==24
    assert len(rows)==len(set(x['text'] for x in rows))==72
    prior=[tables/'key.json']
    old=here.parents[1]/'Blind_Recovery'/'tables'
    prior.extend(old/f for f in ['role_key.json','held_language.json','novel_language.json','transfer_language.json','final_language.json'] if (old/f).exists())
    clean=lambda s:' '.join(s.lower().split())
    previous={clean(x['text']) for k in prior for x in json.loads(k.read_text())}
    assert not previous.intersection(clean(x['text']) for x in rows)
    assert all(x['style']==i%3 and x['id']==i and x['rule']==menu[i//3] for i,x in enumerate(rows))
    for s in range(3):
        runs=[plan(r,s) for r in menu]
        assert Counter(z[4:] for z in runs)==Counter({flags:6 for flags in product(range(2),repeat=2)})
        for col in range(4):
            assert Counter(z[col] for z in runs)==Counter({k:4 for k in descriptions})
        for flags in product(range(2),repeat=2):
            assert Counter(z[2]%3 for z in runs if z[4:]==flags)=={0:3,2:3}
    signatures=set()
    worlds=list(product(permutations(range(3)),repeat=3))
    for r in menu:
        x,y,u,v=r
        assert x//3!=y//3 and u//3==v//3 and u!=v and u//3 not in (x//3,y//3)
        sig=[]
        for world in worlds:
            at=lambda k:world[k//3][k%3]
            target=at(u if at(x)==at(y) else v)
            sig.append(target)
            for s in range(3):
                a,b,p,q,same,_=plan(r,s)
                assert at(p if (at(a)==at(b))==same else q)==target
        assert Counter(sig)=={0:72,1:72,2:72}
        signatures.add(tuple(sig))
    assert len(signatures)==24

if __name__=='__main__':
    assert __debug__
    rows=[dict(id=3*i+s,style=s,rule=r,text=render(r,s))for i,r in enumerate(menu)for s in range(3)]
    check(rows)
    data=(json.dumps(rows,ensure_ascii=False,indent=2)+'\n').encode()
    (here/'key.json').write_bytes(data)
    print('PASS',len(rows),'key SHA256',hashlib.sha256(data).hexdigest())
