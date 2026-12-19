"""Generate conditional retry requests from ranks alone. No scene, model or outcome inputs."""
from pathlib import Path
from collections import Counter
from itertools import permutations, product, combinations
import hashlib
import json

DEST = Path(__file__).resolve().parents[1] / 'tables' / 'novel_language.json'
EXT = (0, 2, 3, 5, 6, 8)
# All phrases identify one cup from the original three failed attempts.
PHRASES = {
    0: ("the cup you tried first", "the cup from the earliest attempt", "the first cup you attempted"),
    2: ("the cup you tried last", "the cup from the most recent attempt", "the last cup you attempted"),
    3: ("the cup with the smallest absolute y-axis alignment error", "the cup whose y-axis alignment error was closest to zero", "the cup with the least y-axis misalignment in magnitude"),
    5: ("the cup with the largest absolute y-axis alignment error", "the cup whose y-axis alignment error was farthest from zero", "the cup with the greatest y-axis misalignment in magnitude"),
    6: ("the cup with the smallest minimum gripper-to-rim gap during approach", "the cup whose rim the gripper came closest to on approach", "the cup with the shortest gripper-to-rim distance at closest approach"),
    8: ("the cup with the largest minimum gripper-to-rim gap during approach", "the cup whose rim stayed farthest from the gripper even at closest approach", "the cup with the longest gripper-to-rim distance at closest approach"),
}


def rules():
    # Cross the two extremes for each unordered test-axis pair. Alternate
    # which endpoint on the remaining axis is used on a match.
    out = []
    for a,b in combinations(range(3),2):
        c = 3-a-b
        for i,j in product((0,2),repeat=2):
            u = 0 if i==j else 2
            x,y = 3*a+i,3*b+j
            if (a,b)==(0,2):
                x,y = y,x
            out.append((x,y,3*c+u,3*c+2-u))
    return sorted(out)


def wording(rule, style):
    x,y,u,v = (PHRASES[k][style] for k in rule)
    if style==0:
        return f"If {x} is also {y}, retry {u}. Otherwise, retry {v}."
    if style==1:
        return f"Compare {x} with {y}. Do both descriptions identify the same cup? If yes, try again with {u}. If no, try again with {v}."
    return (f"Choose {v} for the retry unless {x} and {y} are one and the same cup. "
            f"In that case, choose {u} instead.")


def choose(order, rule):
    x,y,u,v = rule
    def get(k):
        return order[k//3][k%3]
    same = get(x)==get(y)
    return same, get(u) if same else get(v)


def verify(panel):
    # Each axis is a permutation of the cup identities from smallest to largest.
    worlds = list(product(list(permutations(range(3))), repeat=3))
    assert len(worlds)==216
    prior = {tuple(w[a][i] for w in worlds) for a,i in product(range(3),repeat=2)}
    for a,b in permutations(range(3),2):
        for i,j in product((0,2), repeat=2):
            prior.add(tuple([cup for cup in w[b] if cup!=w[a][i]][j//2] for w in worlds))
    assert len(prior)==33
    assert len(panel)==len(set(panel))==12
    assert all(Counter(r[k] for r in panel)==Counter({x:2 for x in EXT}) for k in range(4))
    novel = set()
    for r in panel:
        x,y,u,v = r
        assert x//3!=y//3 and u!=v and u//3==v//3 and {x//3,y//3,u//3}==set(range(3))
        cases = [choose(w,r) for w in worlds]
        behavior = tuple(answer for same,answer in cases)
        assert behavior not in prior and behavior not in novel
        novel.add(behavior)
        assert Counter(cases)==Counter({(flag,cup):24 if flag else 48
                                        for flag in (True,False) for cup in range(3)})
        # Both selected cups always differ, so swapping the branch changes all outputs.
        assert all(choose(w,(x,y,v,u))[1]!=answer for w,answer in zip(worlds,behavior))
        assert all(Counter(behavior)[cup]==72 for cup in range(3))
    return len(worlds),len(prior),len(novel)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions required")
    panel = rules()
    counts = verify(panel)
    rows = [dict(id=3*i+s,style=s,rule=list(r),text=wording(r,s))
            for i,r in enumerate(panel) for s in range(3)]
    assert len(rows)==len({r['text'] for r in rows})==36
    raw = (json.dumps(rows,ensure_ascii=False,indent=2)+'\n').encode()
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_bytes(raw)
    print('worlds, old, novel',counts,'queries',len(rows),'sha256',hashlib.sha256(raw).hexdigest())
