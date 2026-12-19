"""Independent same-question direction audit of the 800-start panel.
Python >= 3.10, standard library. Read sealed raw decisions and branch outcomes only.
Keys use exact question strings; targets are checked afterwards, not used for matching.
"""
from pathlib import Path
import hashlib
import json
import csv

BASE = Path(__file__).resolve().parents[1] / "experiments"
HELD = BASE/"out/held"
ARMS = ("two", "two_flip_B", "two_flip_T", "two_fix_B", "two_fix_T")
N = 800

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()

def branches():
    with (BASE/"panda/endpoints800.csv").open() as f:
        rows = list(csv.DictReader(f))
    table = {(int(r["scene"]),r["initial_sha256"],r["action"],side):int(r[col])
             for r in rows for side,col in (("L","left_success"),("R","right_success"))}
    assert len(table) == len(rows)*2 == 4*N
    assert all(value in (0,1) and (not value or act==side)
               for (s,key,act,side),value in table.items())
    return table

def extract(name,table):
    path = HELD/name/"reads.jsonl"
    h = sha(path)
    assert h == json.loads((path.parent/"closed.json").read_text())["read_sha256"]
    assert f"{h}  out/held/{name}/reads.jsonl" in (HELD/"pre_score.sha256").read_text().splitlines()
    cells = {a:{} for a in ARMS}
    with path.open() as f:
        for row in f:
            r = json.loads(row)
            arm = r["arm"]
            if arm not in cells:
                continue
            s, p, out, target = r["scene"], r["physical_id"], r["output"], r["target"]
            key = (s,p,r["round"],r["family"],r["template"],r["question"])
            assert key not in cells[arm] and not r["writer_invalid"] and not r["reader_invalid"]
            cells[arm][key] = dict(output=out, target=target, action=int(out==target),
                                   lift=table[s,p,out,target])
    assert all(len(a) == 12*N and a.keys() == cells["two"].keys() for a in cells.values())
    return cells

def rate(x,n):
    return dict(count=x, denominator=n, fraction=x/n if n else None)

def direction(pairs, change):
    n = len(pairs)
    changed = sum(a["output"]!=b["output"] for a,b in pairs)
    ans = dict(expected="switch" if change else "stay", changed=rate(changed,n))
    for endpoint in ("action","lift"):
        before = sum(a[endpoint] for a,_ in pairs)
        after = sum(b[endpoint] for _,b in pairs)
        correct_transition = [(a,b) for a,b in pairs if (a["output"]!=b["output"]) == change and b[endpoint]]
        both = sum(a[endpoint] for a,_ in correct_transition)
        assert both == sum(a[endpoint] and b[endpoint] for a,b in pairs)
        ans[endpoint] = dict(before_ok=before, after_ok=after,
            expected_move_and_after_ok_given_before_ok=rate(both,before),
            expected_move_and_after_ok_all=rate(len(correct_transition),n),
            both_ok_all=rate(both,n))
    return ans

def repair(pairs):
    ans = {}
    for endpoint in ("action","lift"):
        before = sum(a[endpoint] for a,_ in pairs)
        after = sum(b[endpoint] for _,b in pairs)
        rescued = sum(not a[endpoint] and b[endpoint] for a,b in pairs)
        harmed = sum(a[endpoint] and not b[endpoint] for a,b in pairs)
        assert after-before == rescued-harmed
        n = len(pairs)
        ans[endpoint] = dict(n=n, before_ok=before, after_ok=after, rescued=rescued,
            harmed=harmed, net=after-before, delta=(after-before)/n,
            rescued_given_error=rate(rescued,n-before), harmed_given_ok=rate(harmed,before))
    return ans

def audit(name,table):
    cells = extract(name,table)
    output = {}
    for arm in ARMS[1:]:
        output[arm] = {}
        flip = arm.startswith("two_flip_")
        for family in "BT":
            change = flip and family == arm[-1]
            pairs = [(a,cells[arm][k]) for k,a in cells["two"].items() if k[3]==family]
            assert len(pairs) == N*6 and all((a["target"]!=b["target"]) == change for a,b in pairs)
            output[arm][family] = direction(pairs,change) if flip else repair(pairs)
    return output

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O.")
    table = branches()
    out = dict(scenes=N, unit="paired questions within scenes, not independent physical trials",
       match="scene, physical ID, round, family, template, exact unchanged question",
       action="selected skill side matches target", lift="simulation endpoint for selected skill and target",
       expected_move="switch iff relevant history flipped; stay iff irrelevant history flipped",
       conditional="desired move and correct after among the pairs correct before, at the same endpoint",
       all="desired move and correct after among all pairs; both_ok_all additionally requires correct before")
    for panel in ("gg","qg","qq"):
        out[panel] = audit(panel,table)
    path = BASE/"direction_results.json"
    path.write_text(json.dumps(out, indent=2)+"\n")
    print("Verified",path)
