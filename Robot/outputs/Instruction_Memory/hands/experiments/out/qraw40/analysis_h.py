"""Summarize complete scene/arm cells in RUN_DIR/predictions.jsonl.

Use one directory per model, split and protocol version. All reported proportions
are fractions. CI resampling units are independent scenes, never phrasings.
Invalid model responses count as failures. Incomplete or duplicate cells are
excluded with warnings, not imputed. Only the short-long D contrast is primary.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

REPS, SEED = 20000, 20261218
KEYS = tuple(product('LR', 'BT', range(3)))
OTHER = {'L': 'R', 'R': 'L'}
FLAGS = ('success', 'correct', 'writer_invalid', 'reader_invalid')


def average(values):
    v = list(values)
    return sum(v) / len(v) if v else None


def interval(v):
    """Percentile interval for equally weighted, paired scene means."""
    if len(v) < 2:
        return None
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(v, (min(512, REPS-i), len(v))).mean(axis=1)
             for i in range(0, REPS, 512)]
    return np.quantile(np.concatenate(draws), [.025, .975]).tolist()


def read_cells(path, warnings):
    groups, cells = defaultdict(list), defaultdict(dict)
    with path.open(encoding='utf-8') as fh:
        for i, line in enumerate(fh, 1):
            try:
                r = json.loads(line)
                groups[int(r['scene']), str(r['arm'])].append(r)
            except (TypeError, ValueError, KeyError):
                warnings.append(f'line {i}: unable to identify scene/arm')
    for (s, a), rows in sorted(groups.items()):
        try:
            cell = {(r['target'], r['family'], int(r['template'])): r for r in rows}
            if len(rows) != 12 or set(cell) != set(KEYS):
                raise ValueError(f'{len(rows)} rows, {len(cell)} unique keys, expected 12')
            for (target, _, _), r in cell.items():
                for k in FLAGS:
                    if r[k] not in (0, 1, '0', '1'):
                        raise ValueError(f'nonbinary {k}')
                    r[k] = int(r[k])
                ok = not (r['writer_invalid'] or r['reader_invalid'])
                if r['correct'] != int(ok and r['action'] == target) or (
                    not ok and r['success']) or (ok and r['action'] not in OTHER):
                    raise ValueError('action, validity and scores disagree')
            if len({r['writer_invalid'] for r in rows}) != 1:
                raise ValueError('inconsistent writer flags')
            cells[a][s] = cell
        except (ValueError, KeyError, TypeError) as e:
            warnings.append(f'skipped scene {s}, arm {a}: {e}')
    return cells


def scene_metrics(c):
    out = {k: average(r[k] for r in c.values()) for k in FLAGS}
    for f in 'BT':
        for k in ['success', 'correct', 'reader_invalid']:
            out[f+'_'+k] = average(c[q][k] for q in KEYS if q[1] == f)
    out['invalid'] = average(int(r['writer_invalid'] or r['reader_invalid']) for r in c.values())
    out['chosen_and_lifted'] = average(r['correct'] * r['success'] for r in c.values())
    per_target = []
    for side in 'LR':
        b, t = [sum(c[side, f, i]['success'] for i in range(3)) for f in 'BT']
        cross = (b*(3-t) + t*(3-b)) / 9
        within = (b*(3-b) + t*(3-t)) / 6
        per_target.append(dict(cross=cross, within=within, D=cross-within,
                               joint_success=b*t/9, all_six=int(b+t == 6)))
    out.update({k: average(g[k] for g in per_target) for k in per_target[0]})
    return out


def compare(cells, metrics, ids):
    if not ids:
        return {'n': 0}
    diffs = [metrics['short'][s]['D'] - metrics['long'][s]['D'] for s in ids]
    sd = float(np.std(diffs, ddof=1)) if len(ids) > 1 else None
    out = dict(n=len(ids), reads_per_arm=12*len(ids), delta=average(diffs),
               ci95=interval(diffs), sd=sd,
               power_n=math.ceil((2.80*sd/.05)**2) if sd else None)
    for a in ['short', 'long']:
        for k in ('D', 'success', 'correct', 'B_success', 'T_success', 'joint_success'):
            out[k+'_'+a] = average(metrics[a][s][k] for s in ids)
    for i, j, name in [(1, 0, 'short_only'), (0, 1, 'long_only'),
                       (0, 0, 'both_fail'), (1, 1, 'both_success')]:
        out[name] = sum(cells['short'][s][q]['success'] == i and
                        cells['long'][s][q]['success'] == j for s in ids for q in KEYS)
    return out


def intervention(cells, prefix, ids, family='all'):
    """Compare directed changes within scenes, retaining the original request."""
    by_type = {'relevant': [], 'irrelevant': []}
    diff = []
    for s in ids:
        rates = []
        for relation, records in by_type.items():
            values = []
            for side, f, i in KEYS:
                if family != 'all' and f != family:
                    continue
                relevant = relation == 'relevant'
                edit = f if relevant else ('B' if f == 'T' else 'T')
                reverse = prefix == 'flip' and relevant
                orig = cells['short'][s][side, f, i]
                new = cells[prefix+'_'+edit][s][OTHER[side] if reverse else side, f, i]
                valid = all(not (r['writer_invalid'] or r['reader_invalid']) for r in (orig, new))
                moved = valid and orig['action'] != new['action']
                y, z = orig['success'], new['success']
                if prefix == 'rescue':
                    values.append(dict(before=y, after=z, rescued=(1-y)*z, harmed=y*(1-z), net=z-y))
                else:
                    directed = valid and (moved == reverse) and new['correct']
                    values.append(dict(correct=new['correct'], changed=int(moved),
                                       directed_correct=int(directed), both_lifted=int(y and z),
                                       valid_pair=int(valid), after=z))
            records.extend(values)
            rates.append(average(r['after' if prefix == 'rescue' else 'changed'] for r in values))
        diff.append(rates[0] - rates[1])
    out = {'n': len(ids)}
    if ids:
        for name, rows in by_type.items():
            out[name] = {k: sum(r[k] for r in rows) for k in rows[0]}
            out[name]['reads'] = len(rows)
            out[name]['rates'] = {k: average(r[k] for r in rows) for k in rows[0]}
        out['success_gap' if prefix == 'rescue' else 'change_gap'] = average(diff)
        out['ci95'] = interval(diff)
    return out


def analyze(folder):
    folder = Path(folder)
    warnings = []
    cells = read_cells(folder/'predictions.jsonl', warnings)
    stats = {a: {s: scene_metrics(c) for s, c in g.items()} for a, g in cells.items()}
    arms, detail = {}, []
    for a, group in stats.items():
        for s, row in group.items():
            detail.append(dict(scene=s, arm=a, **row))
        m = {k: average(x[k] for x in group.values()) for k in next(iter(group.values()))}
        m.update(n=len(group), reads=12*len(group),
                 success_given_correct=m['chosen_and_lifted']/m['correct'] if m['correct'] else None)
        arms[a] = m

    def paired(*names):
        sets = [set(cells.get(a, {})) for a in names]
        ids = set.intersection(*sets)
        if all(sets) and ids != set.union(*sets):
            warnings.append(f'{names}: only {len(ids)} complete matched scenes')
        return sorted(ids)

    ids = paired('short', 'long')
    valid = [s for s in ids if not any(stats[a][s]['writer_invalid'] for a in ('short', 'long'))]
    result = dict(arms=arms, primary=compare(cells, stats, ids),
                  valid_writers=compare(cells, stats, valid), warnings=warnings,
                  bootstrap=dict(seed=SEED, draws=REPS, cluster='scene', ci='percentile 95%'))
    for name in ['rescue', 'flip']:
        matched = paired('short', name+'_B', name+'_T')
        result[name] = intervention(cells, name, matched)
        if matched:
            for f in 'BT':
                result[name][f] = intervention(cells, name, matched, f)
    with (folder/'by_scene.csv').open('w', newline='') as out:
        w = csv.DictWriter(out, fieldnames=list(detail[0]) if detail else ['scene', 'arm'])
        w.writeheader()
        w.writerows(detail)
    (folder/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    report = analyze(sys.argv[1])
    print(json.dumps(dict(primary=report['primary'], warnings=report['warnings'][:10])))
