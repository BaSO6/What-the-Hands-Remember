"""Build the unused half of the balanced conditional panel without loading trial data."""
import hashlib
import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / 'tables' / 'transfer_language.json'
EXT = (0,2,3,5,6,8)
WORDS = {
    0: ("the cup attempted earliest", "the cup you tried before the others", "the cup from your first attempt"),
    2: ("the cup attempted latest", "the cup you tried after the others", "the cup from your last attempt"),
    3: ("the cup with the smallest absolute y-axis alignment error", "the cup whose y-axis alignment error was nearest to zero", "the cup with the least y-axis misalignment in magnitude"),
    5: ("the cup with the largest absolute y-axis alignment error", "the cup whose y-axis alignment error was furthest from zero", "the cup with the greatest y-axis misalignment in magnitude"),
    6: ("the cup with the smallest minimum 3D gap from the gripper to the grasp point during approach", "the cup whose grasp point the gripper came nearest to in 3D on approach", "the cup with the shortest 3D distance from the gripper to the grasp point at closest approach"),
    8: ("the cup with the largest minimum 3D gap from the gripper to the grasp point during approach", "the cup whose grasp point was farthest from the gripper in 3D even at closest approach", "the cup with the longest 3D distance from the gripper to the grasp point at closest approach"),
}


def wording(rule,s):
    x,y,u,v = (WORDS[k][s] for k in rule)
    return (
        f"Check whether {x} is the same as {y}. A match means you should retry {u}. With no match, retry {v}.",
        f"If {x} and {y} are different cups, give {v} another try. If they are the same cup, retry {u} instead.",
        f"Retry {u} when both descriptions refer to one cup, and retry {v} when they refer to different cups. The descriptions to compare are “{x}” and “{y}”.",
    )[s]


def rules():
    ordered = []
    for a,b in ((0,1),(1,2),(2,0)):
        c = 3-a-b
        for i,j in product((0,2),repeat=2):
            h = 2 if i==j else 0
            ordered.append((3*a+i,3*b+j,3*c+h,3*c+2-h))
    return sorted(ordered)


def verify(panel):
    p = list(product(permutations(range(3)),repeat=3))
    assert len(p)==216
    def get(w,k):
        return w[k//3][k%3]
    def sig(x,y,u,v):
        return tuple(get(w,u if get(w,x)==get(w,y) else v)for w in p)
    # Independently rebuild all antecedents, both consequent orientations and
    # the former panel's truth tables, identifying antecedents modulo reversal.
    universe, old = set(),set()
    for x,y in combinations(EXT,2):
        if x//3==y//3:
            continue
        z = 3*(3-x//3-y//3)
        for u,v in ((z,z+2),(z+2,z)):
            h=sig(x,y,u,v)
            assert h==sig(y,x,u,v)
            universe.add(h)
            if (x%3==y%3)==(u%3==0):
                old.add(h)
    simple={tuple(get(w,k) for w in p) for k in range(9)}
    simple.update(tuple([c for c in w[b] if c!=w[a][i]][j] for w in p)
                  for a,b in permutations(range(3),2) for i,j in product((0,2),(0,-1)))
    fresh={sig(*r)for r in panel}
    assert len(simple)==33 and len(universe)==24 and len(old)==12
    assert len(panel)==len(fresh)==12 and fresh==universe-old and not (fresh&simple)
    for x,y,u,v in panel:
        assert sig(y,x,v,u) in old
        assert sig(y,x,u,v)==sig(x,y,u,v)
        assert all(a!=b for a,b in zip(sig(x,y,u,v),sig(x,y,v,u)))
        assert Counter((get(w,x)==get(w,y),k) for w,k in zip(p,sig(x,y,u,v)))==Counter({
            (flag,k):24 if flag else 48 for k in range(3)for flag in (True,False)})
    for k in range(4):
        assert Counter(r[k]for r in panel)==Counter({i:2 for i in EXT})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    panel=rules()
    verify(panel)
    out=[dict(id=3*n+s,style=s,rule=list(r),text=wording(r,s))for n,r in enumerate(panel)for s in range(3)]
    assert len(out)==len({r['text']for r in out})==36
    raw=(json.dumps(out,ensure_ascii=False,indent=2)+'\n').encode()
    DEST.write_bytes(raw)
    print('PASS',len(out),hashlib.sha256(raw).hexdigest())
