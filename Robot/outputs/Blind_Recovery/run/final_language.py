"""Freeze a new paraphrase-only evaluation for the entire conditional family.
Inputs are the abstract selector grammar and permutations, never observations.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path

DEST = Path(__file__).resolve().parents[1]/'tables'/'final_language.json'
EXT = (0, 2, 3, 5, 6, 8)
PHRASE = {
    0: ("the cup you went for first", "the cup from the very first grasp attempt"),
    2: ("the cup you went for last", "the cup from the final grasp attempt"),
    3: ("the cup with the smallest y-axis alignment error in absolute terms", "the cup with the least deviation from the intended y-axis position"),
    5: ("the cup with the largest y-axis alignment error in absolute terms", "the cup with the greatest deviation from the intended y-axis position"),
    6: ("the cup whose grasp point the gripper came closest to in 3D during approach", "the cup with the smallest 3D gap between gripper and grasp point at closest approach"),
    8: ("the cup whose grasp point remained furthest from the gripper in 3D even at closest approach", "the cup with the largest 3D gap between gripper and grasp point at closest approach"),
}


def panel():
    rules = []
    for a,b in ((0,1),(1,2),(2,0)):
        c=3-a-b
        for i,j,k in product((0,2),repeat=3):
            rules.append((3*a+i,3*b+j,3*c+k,3*c+2-k))
    return sorted(rules)


def plan(rule,style):
    x,y,u,v=rule
    # The same comparison occurs with both branch mappings. Its wording plan is
    # independent of that mapping. Within each rule both forms reverse the order
    # of condition referents, branch mentions, and condition vs. goal.
    i,j=x%3//2,y%3//2
    pair = x//3
    positive = bool((i,j,i^j)[pair]^style)
    test_first = bool((j,i^j,i)[pair]^style)
    reverse = bool((i^j,i,j)[pair]^style)
    first,second=(x,y) if not reverse else (y,x)
    yes,no=(u,v) if positive else (v,u)
    return first,second,yes,no,positive,test_first


def wording(rule,style):
    a,b,c,d,positive,test_first=plan(rule,style)
    x,y,u,v=(PHRASE[k][style] for k in (a,b,c,d))
    if style==0:
        relation = "the same cup" if positive else "two different cups"
        criterion = f"When I say “{x}” and “{y}”, am I describing {relation}?"
        if test_first:
            return f"{criterion} If so, give {u} another go. If not, give {v} another go."
        return (f"Retry {u} if the answer is yes. Retry {v} if the answer is no. {criterion}")
    criterion = f"{x} is also {y}" if positive else f"{x} is distinct from {y}"
    if test_first:
        return f"If {criterion}, make the next grasp on {u}. In the other case, try again on {v}."
    return f"Go back to {u} if {criterion}. In all other cases, go back to {v} for the retry."


def verify(rules,rows):
    worlds = list(product(permutations(range(3)),repeat=3))
    assert len(worlds)==216
    def get(w,k):
        return w[k//3][k%3]
    def sig(r):
        x,y,u,v=r
        return tuple(get(w,u if get(w,x)==get(w,y) else v) for w in worlds)
    all_rules = {(x,y,u,v) for x,y in combinations(EXT,2) if x//3!=y//3
                 for u,v in permutations(EXT,2) if u//3==v//3 and u//3 not in (x//3,y//3)}
    assert len(rules)==len(all_rules)==len(set(map(sig,rules)))==24
    assert set(map(sig,rules))==set(map(sig,all_rules))
    assert len({r['text'] for r in rows})==len(rows)==48
    for r in rules:
        for style in (0,1):
            a,b,c,d,pos,test_first=plan(r,style)
            answers=tuple(get(w,c if (get(w,a)==get(w,b))==pos else d) for w in worlds)
            assert answers==sig(r) and Counter(answers)==Counter({z:72 for z in range(3)})
        plans=[plan(r,s) for s in (0,1)]
        assert plans[0][:4]==(plans[1][1],plans[1][0],plans[1][3],plans[1][2])
        assert all(plans[0][i]!=plans[1][i] for i in (4,5))
    for s in (0,1):
        seq=[plan(r,s)for r in rules]
        assert Counter(p[4:] for p in seq)==Counter({k:6 for k in product((False,True),repeat=2)})
        assert all(Counter(r[k] for r in rules)==Counter({t:4 for t in EXT})for k in range(4))
        assert all(Counter(p[k]%3 for p in seq)==Counter({0:12,2:12}) for k in range(4))
        # Within each style and condition structure, both possible outcomes'
        # ranks occur equally often in the first and second response mentions.
        for t in (False,True):
            for pos in (False,True):
                for c in (2,3):
                    assert Counter(p[c]%3 for p in seq if p[4:]==(pos,t))==Counter({0:3,2:3})
    assert all(r['id']==i and r['style']==i%2 and r['rule']==list(rules[i//2]) for i,r in enumerate(rows))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    rules=panel()
    rows=[dict(id=2*i+s,style=s,rule=list(r),text=wording(r,s))for i,r in enumerate(rules)for s in range(2)]
    verify(rules,rows)
    payload=(json.dumps(rows,ensure_ascii=False,indent=2)+'\n').encode()
    DEST.write_bytes(payload)
    print('PASS',len(rows),'generator',sha256(Path(__file__).read_bytes()).hexdigest(),'panel',sha256(payload).hexdigest())
