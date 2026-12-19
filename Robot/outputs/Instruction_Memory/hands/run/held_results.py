"""Offline rescore of the sealed six-flash (800 start) study. Requires NumPy.
Run with Python 3.10+ from any working directory, without -O. All rates are fractions.
"""
from pathlib import Path
import csv, hashlib, json, random
import numpy as np
from analysis_h import interval, REPS, SEED

ROOT = Path(__file__).resolve().parents[1] / "experiments"
HELD = ROOT / "out/held"
N = 800

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def jsonl(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)

def read(p):
    return json.loads(p.read_text())

def physical():
    for line in (HELD/"pre_score.sha256").read_text().splitlines()[1:]:
        h, f = line.split("  ")
        assert sha(ROOT/f) == h, f
    frames = ROOT/"panda/public800"
    with (frames/"calibration.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(set(r["initial_sha256"] for r in data)) == len(data) == N
    for s, r in enumerate(data):
        assert int(r["scene"]) == s and sha(frames/"frames"/f"{s:03}.png") == r["frame_sha256"]
    y = np.full((N, 2, 2), -1, dtype=np.int8)
    with (ROOT/"panda/endpoints800.csv").open() as f:
        for r in csv.DictReader(f):
            s = int(r["scene"])
            assert r["initial_sha256"] == data[s]["initial_sha256"]
            d = "LR".index(r["action"])
            assert (y[s,d] == -1).all()
            y[s,d] = int(r["left_success"]), int(r["right_success"])
    assert np.isin(y, [0,1]).all()
    return data, y

def shortcuts(data, y):
    ev = HELD/"events"
    seed = read(ev/"stimulus_config.json")["seed"]
    obs = list(jsonl(ev/"observations.jsonl"))
    changes = list(jsonl(ev/"counterfactuals.jsonl"))
    assert len(obs) == len(changes) == N
    counts = {k:dict(n=N, correct=0, skill_success=0) for k in ("old_mark_side", "opposite_last_green_side","opposite_last_green_id")}
    # Predict the side of the red / first cup. Complementing the query gives the other side.
    for s, (r, c) in enumerate(zip(obs, changes)):
        assert s == r["scene"] == c["scene"] and r["physical_id"] == data[s]["initial_sha256"]
        k = list(range(8))
        stable = int(hashlib.sha256(str((seed,'layouts',s//8)).encode()).hexdigest()[:16], 16)
        random.Random(stable).shuffle(k)
        start, end = k[s%8] & 1, (k[s%8] >> 1) & 1
        assert r["current"] == ("AB","BA")[end]
        event = r["history"][c["round"]-1]
        assert event.replace("|","") == c["flip_T"].replace("|","")
        assert event.split("|")[1][::-1] == c["flip_T"].split("|")[1]
        assert c["flip_B"][4] != event[4] and event[5:] == c["flip_B"][5:]
        mark, t, last = ["AB".index(v) for v in (event[4], event.split("|")[1][0], event[-1])]
        for a, (pred, target) in zip(counts.values(), [(mark^start, mark^end), (1^last^start, t^end), (1^last^end, t^end)]):
            a["correct"] += int(pred == target)
            a["skill_success"] += int(y[s,pred,target])
    return changes, counts

FAM = {"all":slice(None), "B":slice(0,1), "T":slice(1,2)}

def diff(a,b):
    x = a - b
    v = x.mean(axis=(1,2,3))
    return dict(delta=float(v.mean()), ci95=interval(v), n=x.size,
                rescued=int((x==1).sum()), harmed=int((x==-1).sum()),
                unchanged=int((x==0).sum()), scenes_net_positive=int((v>0).sum()),
                scenes_net_negative=int((v<0).sum()))

def vocab(w):
    path = HELD/(w+"factor")
    raw = list(jsonl(path/"factor.jsonl"))
    out = {}
    for a, versions in [("two", ("b","t")), ("iso", ("iso_b","iso_t"))]:
        unique = {(r["version"],r["prompt"]):r for r in raw if r["version"] in versions}
        vals = list(jsonl(path/(a+".jsonl")))
        assert len(set(r["input"] for r in vals)) == len(vals) == 64
        ok = [sum(r["pair"][i] == (r["input"][4], r["input"].split("|")[1][0])[i] for r in vals) for i in (0,1)]
        out[a] = dict(words=len(vals), correct_B=ok[0], correct_T=ok[1], unique_prompts=len(unique),
            valid_unconstrained=sum(r["output"].strip() in ("A","B") for r in unique.values()),
            total_prompt_tokens=sum(r["ntok"] for r in unique.values()))
    return out

def verify(run, data, y, changes):
    root = HELD/run
    closed = read(root/"closed.json")
    for k, names in [("read",["reads.jsonl"]), ("write",["memories.jsonl","writes.jsonl"]), ("cfg",["sealed.json","protocol.json"])]:
        for name in names:
            assert sha(root/name) == closed[k+"_sha256"]
    assert read(root/"sealed.json")["sha256"] == closed["write_sha256"]
    summary = read(root/"summary.json")
    assert not summary["warnings"]
    arms = list(summary["arms"])
    assert closed["reads"] == len(arms)*12*N == 249600
    act = {a:np.full((N,2,2,3),-1,dtype=np.int8) for a in arms}
    q = {a:{} for a in ["two","two_flip_B","two_flip_T"]}
    count = 0
    for r,p in zip(jsonl(root/"reads.jsonl"), jsonl(root/"predictions.jsonl"), strict=True):
        count += 1
        s, a = r["scene"], r["arm"]
        assert r["physical_id"] == data[s]["initial_sha256"] and r["round"] == changes[s]["round"]
        for k in ("physical_id","scene","arm","target","family","template","round","writer_invalid","reader_invalid"):
            assert p[k] == r[k]
        assert not r["reader_invalid"] and not r["writer_invalid"]
        d,f,i = "LR".index(r["target"]), "BT".index(r["family"]),r["template"]
        b = "LR".index(r["output"])
        assert p["action"] == r["output"] and p["success"] == y[s,b,d] and p["correct"] == int(d==b)
        assert act[a][s,d,f,i] == -1
        act[a][s,d,f,i] = b
        if a in q:
            key = (s,d^int(a=="two_flip_" + r["family"]),f,i)
            q[a][key] = r["question"]
    assert count == closed["reads"] and q["two"] == q["two_flip_B"] == q["two_flip_T"]
    rates, succ = {}, {}
    for a, choices in act.items():
        assert choices.min() >= 0
        targets = np.arange(2)[None,:,None,None]
        correct = (choices == targets)
        succ[a] = y[np.arange(N)[:,None,None,None],choices,targets]
        rates[a] = {}
        for fam, sl in FAM.items():
            for label,x in [("success",succ[a]),("correct",correct)]:
                key = label if fam=="all" else fam+"_"+label
                val = float(x[:,:,sl].mean())
                assert abs(val-summary["arms"][a][key]) < 1e-10
                rates[a][key] = val
    paired = {a+"_minus_two":{fam:diff(succ[a][:,:,sl],succ["two"][:,:,sl]) for fam,sl in FAM.items()}
              for a in ("iso","two_fix_T","two_fix_B")}
    flip = {}
    for a in ("two_flip_B","two_flip_T"):
        flip[a] = {}
        for fam,sl in list(FAM.items())[1:]:
            b = act[a][:,:,sl]
            if fam == a[-1]:
                b = b[:,::-1]
            changed = (b != act["two"][:,:,sl])
            flip[a][fam] = dict(n=changed.size, changed=int(changed.sum()),rate=float(changed.mean()))
    return dict(checked_rows=count, rates=rates, paired=paired, same_question_action_changes=flip)

def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O for full verification.")
    data, y = physical()
    changes, counts = shortcuts(data,y)
    report = dict(scenes=N, branch_success_matrix_action_by_target=y.sum(axis=0).tolist(),
        intervals=dict(cluster="scene",kind="paired percentile",reps=REPS,seed=SEED),
        shortcut_checks=counts, encoder={w:vocab(w) for w in "gq"})
    for name in ("gg","qg","qq"):
        report[name] = verify(name,data,y,changes)
    path = ROOT/"held_results.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print("All checks passed",path)

if __name__ == "__main__":
    main()
