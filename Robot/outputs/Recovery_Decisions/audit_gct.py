"""Offline audit of the GCT V21 development archive. Python 3.9+, standard library.

Run from any directory. No simulator, fitting or held-out data. All empirical
maxima use the SAME outcomes for choosing and scoring. They describe the archive,
not a deployable policy or an estimate of the best expected success probability.
"""
import csv
import gzip
import hashlib
import io
import itertools
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
ZIP = OUT.parent.parent.parent / '具身/gct_icml_audit_20261120/gct_icml_audit_20261120.zip'
SHA = '02647c261c2949e222b4aa60ffb3a262aa9b899f5e1793bc8a5d889edafe2b89'
META = 'source11_metadata/'
DIRECTED = ('geometry_stage', 'bounded_geometry', 'readiness_gate6')
RANDOM = 'random_matched'
ACTIONS = ('noop', *DIRECTED, RANDOM)
SELECTORS = ('ridge', 'factorized', 'factorized_pessimistic')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_archive():
    digest = hashlib.sha256()
    with ZIP.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    require(digest.hexdigest() == SHA, 'Unexpected archive SHA-256')
    with ZipFile(ZIP) as z:
        table = defaultdict(dict)
        for row in csv.DictReader(io.StringIO(z.read(
                META + 'DEV_240_CANDIDATES_AND_SELECTORS.csv').decode('utf-8-sig'))):
            key = row['world_id'], int(row['checkpoint_step'])
            a = row['action_variant']
            require(a not in table[key], ('duplicate', key, a))
            table[key][a] = row
        sources = {}
        for path in sorted(z.namelist()):
            if path.startswith('source01_dev/baseline/') and path.endswith('.json.gz'):
                b = json.loads(gzip.decompress(z.read(path)))
                require(b['complete'] and b['case']['cohort'] == 'dev', path)
                sources[b['episode']] = (int(b['success']), b['task'], b['init'],
                                         b['case']['condition'])
        points = []
        for path in sorted(z.namelist()):
            if not path.startswith('source01_dev/paired/') or not path.endswith('/PAIR.json'):
                continue
            p = json.loads(z.read(path))
            key = world, cut = p['episode'], p['cut']
            arms = table.pop(key)
            require(set(arms) == set(ACTIONS) and set(p['arms']) == set(ACTIONS[1:]), key)
            b, task, init, condition = sources[world]
            require(p['task'] == task and b == p['original_success'] and p['valid'], key)
            y0 = int(p['noop_success'])
            repeats = p['noops']
            require(len(repeats) == 2 and repeats[0] == repeats[1]
                    and repeats[0]['success'] == y0, key)
            diff = p['noop_reproducibility']
            require(diff['action_max_diff'] <= 1e-6 and diff['eef_10_max_diff'] <= 1e-5, key)
            d = dict(world=world, task=task, init=init, condition=condition, cut=cut,
                     source=b, noop=y0, agrees=int(b == y0))
            for a, r in arms.items():
                result = p['arms'].get(a)
                y = int(result['success']) if result else y0
                n = int(result['n_effective_edits']) if result else 0
                require(int(r['task_id']) == task and int(r['init_id']) == init
                        and r['perturbation_id'] == condition and r['valid_replay'] == 'True'
                        and int(r['noop_terminal_success']) == y0
                        and json.loads(r['noop_repeats']) == repeats
                        and int(r['branch_terminal_success']) == y
                        and int(r['true_pair_delta']) == y - y0
                        and int(r['effective_edits'] or 0) == n, (key, a))
                d[a] = y
                if result:
                    d[a + '_edits'] = n
                    require(n > 0 or y == y0, ('zero-edit flip', key, a))
            for method in SELECTORS:
                chosen = [a for a in ACTIONS if arms[a]['selected_by_' + method] == 'True']
                require(len(chosen) == 1 and chosen[0] != RANDOM, (key, method))
                d[method] = chosen[0]
            points.append(d)
        require(not table and len(points) == 240 and len(sources) == 120, 'join failed')
        points.sort(key=lambda d: (d['world'], d['cut']))
        first = {}
        for world, grouped in itertools.groupby(points, lambda d: d['world']):
            batch = list(grouped)
            require(len(batch) == 2 and batch[0]['cut'] < batch[1]['cut'], world)
            first[world] = batch[0]['cut']
            for i, d in enumerate(batch):
                d['first'] = int(i == 0)
        mismatch = {(x['episode'], x['cut']) for x in json.loads(z.read(
            META + 'ORIGINAL_VS_CANONICAL_NOOP_DISAGREEMENTS.json'))}
        require(mismatch == {(d['world'], d['cut']) for d in points if not d['agrees']},
                'disagreement list mismatch')
        # Reconcile earliest cuts against the historical selector table.
        choices = {(d['world'], m): (d['cut'], d[m]) for d in points if d['first']
                   for m in SELECTORS}
        for r in csv.DictReader(io.StringIO(z.read(
                META + 'SELECTOR_FIRST_CHECKPOINT_120.csv').decode('utf-8-sig'))):
            require(choices.pop((r['episode'], r['selector'])) ==
                    (int(r['cut']), r['choice']), 'historical selector mismatch')
        require(not choices and len(first) == 120, 'incomplete first panel')
    return points


def act_summary(rows, choices):
    require(len(rows) == len(choices), 'partial action vector')
    pairs = list(zip(rows, choices))
    return dict(success=sum(d[a] for d, a in pairs),
                rescues=sum((1 - d['noop']) * d[a] for d, a in pairs),
                harms=sum(d['noop'] * (1 - d[a]) for d, a in pairs),
                net=sum(d[a] - d['noop'] for d, a in pairs),
                scheduled=sum(a != 'noop' for d, a in pairs),
                edited=sum(a != 'noop' and d[a + '_edits'] > 0 for d, a in pairs))


def panel(rows, menu, label, conflicts):
    # Empirical maximum within each cell. Ties prefer noop, then menu order.
    actions = ('noop', *menu)
    def maximum(key):
        groups = defaultdict(list)
        for d in rows:
            groups[key(d)].append(d)
        best = {k: max(actions, key=lambda a: sum(d[a] for d in g))
                for k, g in groups.items()}
        return act_summary(rows, [best[key(d)] for d in rows])
    ceilings = dict(best_fixed=maximum(lambda d: 0),
                    noop_outcome=maximum(lambda d: d['noop']),
                    noop_outcome_task=maximum(lambda d: (d['noop'], d['task'])),
                    pointwise=maximum(lambda d: (d['world'], d['cut'])))
    counts = [v['success'] for v in ceilings.values()]
    require(counts == sorted(counts), label)
    # Restrict to NOOP failures with at least one successful, effective edit.
    candidates = [(d, tuple(a for a in menu if d[a] and d[a + '_edits'] > 0))
                  for d in rows if not d['noop']]
    rescued = [(d, s) for d, s in candidates if s]
    require(len(rescued) == ceilings['pointwise']['rescues'], label)
    n_pairs = n_disjoint = n_condition = n_condition_disjoint = 0
    for (x, sx), (y, sy) in itertools.combinations(rescued, 2):
        if x['world'] == y['world'] or x['task'] != y['task']:
            continue
        n_pairs += 1
        same = x['condition'] == y['condition']
        n_condition += same
        if set(sx).isdisjoint(sy):
            n_disjoint += 1
            n_condition_disjoint += same
            conflicts.append(dict(panel=label, task=x['task'], world_a=x['world'],
                                  cut_a=x['cut'], condition_a=x['condition'], success_a='|'.join(sx),
                                  world_b=y['world'], cut_b=y['cut'], condition_b=y['condition'],
                                  success_b='|'.join(sy)))
    return dict(ceilings=ceilings, rescuable_points=len(rescued),
                rescuable_worlds=len({d['world'] for d, _ in rescued}),
                same_task_pairs=n_pairs, disjoint_pairs=n_disjoint,
                same_task_condition_pairs=n_condition,
                same_task_condition_disjoint_pairs=n_condition_disjoint)


def save_csv(name, rows):
    with (OUT / ('gct_' + name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    data = read_archive()
    first = [d for d in data if d['first']]
    fixed_cut = [d for d in data if d['cut']==40]
    require(len(fixed_cut)==len({d['world'] for d in fixed_cut})==120, 'Incomplete cut 40')
    groups = dict(cut40=fixed_cut, cut40_agree=[d for d in fixed_cut if d['agrees']],
                  first=first, first_agree=[d for d in first if d['agrees']],
                  all=data, all_agree=[d for d in data if d['agrees']])
    result = dict(archive=ZIP.name, sha256=SHA, paired_files=len(data),
                  candidate_rows=len(data) * len(ACTIONS), source_worlds=len(first),
                  directed=DIRECTED, random_control=RANDOM,
                  interpretation=[
                      'Development archive only. First means earliest archived cut per world, chosen retrospectively.',
                      'Agreement is a sensitivity subset filtered after choosing the cut. All uses two correlated cuts per world.',
                      'NOOP is the verified repeated canonical continuation. Source is the original trajectory.',
                      'Fixed and selector rows are observed terminal results. Ceilings choose and score on identical data.',
                      'NOOP outcome is a privileged binary terminal label, not an estimated risk or a deployable signal.',
                      'Pairs require distinct worlds, same task, NOOP failure and a nonempty set of successful edits on each side.',
                      'Condition is natural procedural or stress, not a match on state or estimated risk.',
                      'Zero-edit branches are retained, checked against NOOP, and counted as scheduled but not edited.'],
                  panels={})
    scores, conflicts = [], []
    for name, rows in groups.items():
        p = dict(n=len(rows), worlds=len({d['world'] for d in rows}),
                 source_success=sum(d['source'] for d in rows),
                 noop_success=sum(d['noop'] for d in rows),
                 disagreements=sum(1 - d['agrees'] for d in rows),
                 fixed={a: act_summary(rows, [a] * len(rows)) for a in ACTIONS},
                 selectors={m: act_summary(rows, [d[m] for d in rows]) for m in SELECTORS},
                 zero_edits={a: sum(d[a + '_edits'] == 0 for d in rows) for a in ACTIONS[1:]},
                 zero_edit_flips=sum(d[a + '_edits'] == 0 and d[a] != d['noop']
                                     for d in rows for a in ACTIONS[1:]))
        for key, menu in [('directed', DIRECTED), ('with_random', ACTIONS[1:])]:
            p[key] = panel(rows, menu, name + '/' + key, conflicts)
        result['panels'][name] = p
        for category in ('fixed', 'selectors', 'directed', 'with_random'):
            methods = p[category].get('ceilings', p[category])
            for method, metrics in methods.items():
                scores.append(dict(panel=name, n=len(rows), category=category,
                                   method=method, **metrics))
        print(name, 'n', len(rows), 'NOOP', p['noop_success'], 'directed',
              {k: v['success'] for k, v in p['directed']['ceilings'].items()})
    save_csv('points', data)
    save_csv('scores', scores)
    save_csv('conflicts', conflicts)
    (OUT / 'gct_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
