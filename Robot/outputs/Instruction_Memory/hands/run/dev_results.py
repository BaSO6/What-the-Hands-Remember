"""Offline audit of the 40 development scenes. Requires Python 3.9+ and NumPy.
From hands run python -B run/dev_results.py. No network access or new inference.
The extra forced-choice analysis never overrides an invalid memory.
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'panda'))
from verify import check
from analysis_h import interval, SEED, REPS

EXP = ROOT / 'experiments'
DEV = ROOT / 'panda/dev'
KEYS = tuple(product('LR', 'BT', range(3)))


def csv_rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_files(p):
    closed = json.loads((p/'closed.json').read_text())
    seal = json.loads((p/'seal.json').read_text())
    for file, key in [('protocol.json', 'cfg'), ('reads.jsonl', 'read'), ('writes.jsonl', 'write')]:
        assert sha((p/file).read_bytes()) == closed[key+'_sha256']
    assert sha((p/'histories.jsonl').read_bytes()) == seal['histories_sha256']
    # Initial seal covers the original 80 writes, ahead of the counterfactual appends.
    prefix = (p/'writes.jsonl').read_bytes().splitlines(keepends=True)[:seal['n']]
    assert seal['n'] == 80 and sha(b''.join(prefix)) == seal['writes_sha256']
    assert {json.loads(row)['arm'] for row in prefix} == {'short', 'long'}
    assert closed['reads'] == 40 * 12 * 9
    return closed['reads']


def writes(p):
    flags = {}
    rows = lines(p/'writes.jsonl')
    for r in rows:
        s = r['output']
        cap = 128 if r['arm'] == 'long' else 16
        assert r['cap'] == cap
        bad = bool(r['cutoff'] or len(s)>cap or not s.strip() or
                   any(ord(ch)<32 or ord(ch)>126 for ch in s))
        mem = '' if bad else s
        assert r['writer_invalid'] == bad and r['memory'] == mem
        assert sha(mem.encode('ascii').ljust(cap)) == r['seal']
        flags[r['scene'], r['arm']] = bad
    assert len(flags) == len(rows) == 160
    summary = {}
    for arm in ('short', 'long', 'flip_B', 'flip_T'):
        group = [r for r in rows if r['arm']==arm]
        summary[arm] = dict(n=len(group), invalid=sum(r['writer_invalid'] for r in group),
                            over_cap_chars=sum(len(r['output'])>r['cap'] for r in group),
                            generation_cutoff=sum(r['cutoff'] for r in group))
    return flags, summary


def disagreement(cell):
    """Estimate cross-family and within-family mismatch by explicit pairs of successes."""
    cross = within = 0
    for side in 'LR':
        b, t = [[cell[side, f, i]['success'] for i in range(3)] for f in 'BT']
        cross += sum(v!=w for v,w in product(b,t))
        within += sum(v!=w for seq in (b,t) for v,w in combinations(seq,2))
    return cross/18, within/12


def summarize(rows):
    n = len(rows)
    correct = sum(r['correct'] for r in rows)
    lifts = sum(r['success'] for r in rows)
    return dict(n=n, correct=correct, accuracy=correct/n, lifts=lifts, success=lifts/n,
                bad_first_token=sum(r['reader_invalid'] for r in rows),
                action_L=sum(r['action']=='L' for r in rows),
                action_R=sum(r['action']=='R' for r in rows),
                tied_logits=sum(r['tie'] for r in rows))


def evaluate(reads, endpoints, flags, forced):
    by_arm = defaultdict(lambda: defaultdict(dict))
    for r in reads:
        s, arm, d = r['scene'], r['arm'], r['target']
        writer = 'short' if arm.startswith('rescue_') else arm
        assert r['writer_invalid'] == flags.get((s,writer), False)
        logits = r['lr_logits']
        assert len(logits)==4 and all(map(math.isfinite, logits))
        tie = max(logits[::2]) == max(logits[1::2])
        chosen = 'LR'[int(np.argmax(logits))%2] if forced else r['output'].strip()
        bad = chosen not in ('L','R')
        act = 'invalid' if bad or r['writer_invalid'] else chosen
        y = 0 if act=='invalid' else int(endpoints[s,act]['left_success' if d=='L' else 'right_success'])
        assert endpoints[s,'L']['initial_sha256']==r['physical_id']
        key = (d,r['family'],r['template'])
        assert key not in by_arm[arm][s]
        by_arm[arm][s][key] = dict(success=y, correct=int(act==d), action=act,
                                   reader_invalid=int(bad), tie=tie)
    stats, D = {}, {}
    for arm, group in by_arm.items():
        assert set(group)==set(range(40))
        assert all(set(c)==set(KEYS) for c in group.values())
        rows = [item for cell in group.values() for item in cell.values()]
        stats[arm] = summarize(rows)
        for f in 'BT':
            stats[arm][f] = summarize([item for c in group.values() for k,item in c.items() if k[1]==f])
        mismatch = [disagreement(group[s]) for s in range(40)]
        D[arm] = [a-b for a,b in mismatch]
        stats[arm].update(cross=float(np.mean([v[0] for v in mismatch])),
                          within=float(np.mean([v[1] for v in mismatch])), D=float(np.mean(D[arm])))
    result = dict(arms=stats)
    for tag,ids in [('primary',list(range(40))),
                    ('valid_writers',[s for s in range(40) if not flags[s,'short'] and not flags[s,'long']])]:
        diffs = [D['short'][s]-D['long'][s] for s in ids]
        result[tag] = dict(n=len(ids), delta=float(np.mean(diffs)) if ids else None, ci95=interval(diffs))
        if ids:
            for a in ('short','long'):
                result[tag][a]=summarize([r for s in ids for r in by_arm[a][s].values()])
    return result, by_arm


def model(p, endpoints):
    n = verify_files(p)
    flags, writer = writes(p)
    rr = lines(p/'reads.jsonl')
    old = lines(p/'predictions.jsonl')
    assert n==len(rr)==len(old)
    greedy, cells = evaluate(rr,endpoints,flags,False)
    for r in old:
        x = cells[r['arm']][r['scene']][r['target'],r['family'],r['template']]
        assert all(x[k]==r[k] for k in x if k!='tie')
    saved = json.loads((p/'summary.json').read_text())
    for tag in ('primary','valid_writers'):
        assert greedy[tag]['n']==saved[tag]['n']
        if greedy[tag]['n']:
            for k in ('delta','ci95'):
                assert np.allclose(greedy[tag][k],saved[tag][k],atol=1e-12,rtol=0)
    forced, _ = evaluate(rr,endpoints,flags,True)
    return dict(writers=writer, full_first_token=dict(Counter(r['output'] for r in rr if r['arm']=='full')),
                greedy=greedy, forced=forced)


if __name__=='__main__':
    check(DEV)
    ep = {(int(r['scene']),r['action']):r for r in csv_rows(DEV/'branches.csv')}
    result = dict(scenes=40, paired_queries_per_arm=480,
        bootstrap=dict(seed=SEED, draws=REPS, unit='scene', ci='percentile 95%'),
        metric='D = cross-family minus within-family mismatch in binary lift success, equally averaged over both targets. Delta = D(16 B) - D(128 B).',
        forced_rule="Take first argmax among L, R, space-L, space-R. Raw first-token failure disregarded only here. Invalid writes remain failures.",
        limits='This development set is diagnostic. Both-valid filtering selects for protocol compliance. Repeated questions share two physical branches per scene.',
        given_side={d:sum(int(ep[s,d][k]) for s in range(40)) for d,k in [('L','left_success'),('R','right_success')]},
        open_gripper_successes=sum(int(r['left_success'])+int(r['right_success']) for r in csv_rows(DEV/'open.csv')))
    for a in ('qraw40','graw40'):
        result[a] = model(EXP/'out'/a,ep)
        print(a,result[a]['greedy']['arms']['full'],result[a]['forced']['arms']['full'])
    (EXP/'dev_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
