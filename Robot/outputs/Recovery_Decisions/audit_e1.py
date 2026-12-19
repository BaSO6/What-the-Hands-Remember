#!/usr/bin/env python3
"""Recount E1 terminal branches and audit saved leave-one-task-out choices.

Requires Python 3.9+ and NumPy. Run from any directory. --verify-raw also
checks all original E1 trajectories and native frames with the archive auditor.
No training, policy inference or physics simulation takes place.
"""
import argparse
import csv
import hashlib
import itertools
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / 'work/e1'
NEXT = ROOT / 'devnext'
MATRIX = E1 / 'WORLD_MATRIX.json'
PAIRS = NEXT / 'input/observable_pairs.csv'
SCORES = NEXT / 'results/history/worlds.csv'
ACTIONS = ('NOOP', 'X_POS', 'X_NEG', 'Y_POS', 'Y_NEG', 'Z_POS', 'Z_NEG')
MODELS = ('M1', 'M2', 'M3', 'M4')
SEEDS = (1729, 2718, 3141)


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        yield from csv.DictReader(f)


def save_csv(name, records):
    with (HERE / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verify_raw(matrix):
    raw = E1 / 'raw'
    freeze, config = read(raw / 'E1_FREEZE.json'), read(raw / 'config.json')
    for name, expected in freeze['code_sha256'].items():
        require(digest(raw / name) == expected, name)
    audit = runpy.run_path(str(raw / 'e1_final_audit.py'))['audit_world']
    for w, r in zip(freeze['worlds'], matrix):
        folder, = (raw / 'runs').glob('e1_dev40_*/' + w['world'])
        require(audit(folder, w, config) == r, w['world'])
    require(len(freeze['worlds']) == len(matrix), 'Frozen panel mismatch')


def load_panel(matrix):
    require(matrix == read(NEXT / 'input/WORLD_MATRIX.json'), 'Different labels in devnext')
    tasks, outcomes = {}, {}
    for w in matrix:
        key = w['world'][-6:]
        require(key not in tasks, 'Duplicate world ' + key)
        tasks[key] = w['task']
        y = {a: w['outcomes'][a]['success'] for a in ACTIONS}
        require(y['NOOP'] == w['y0'] == w['outcomes']['NOOP_REPEAT']['success'], key)
        require(all(v in (0, 1) for v in y.values()), key)
        outcomes[key] = y
    require(Counter(tasks.values()) == {i: 4 for i in range(10)}, 'Unexpected tasks')
    return tasks, outcomes


def panel_stats(tasks, ys):
    fixed = {}
    for a in ACTIONS:
        r = sum(y[a] > y['NOOP'] for y in ys.values())
        h = sum(y[a] < y['NOOP'] for y in ys.values())
        fixed[a] = dict(success=sum(y[a] for y in ys.values()), R=r, H=h, U=r - 2*h)
    partitions = {
        'constant': lambda k: 0,
        'native_label': lambda k: ys[k]['NOOP'],
        'task': lambda k: tasks[k],
        'task_and_native_label': lambda k: (tasks[k], ys[k]['NOOP']),
        'world': lambda k: k,
    }
    hindsight = {}
    for name, classify in partitions.items():
        groups = defaultdict(list)
        for k in ys:
            groups[classify(k)].append(k)
        best = sum(max(sum(ys[k][a] for k in members) for a in ACTIONS)
                   for members in groups.values())
        hindsight[name] = dict(groups=len(groups), success=best)
    return dict(worlds=len(ys), native_success=fixed['NOOP']['success'],
                rescuable=sum(not y['NOOP'] and max(y.values()) for y in ys.values()),
                vulnerable=sum(y['NOOP'] and not min(y.values()) for y in ys.values()),
                fixed=fixed, hindsight=hindsight)


def pair_stats(tasks, ys):
    require(digest(PAIRS) == read(NEXT / 'input/prepare.json')['pairs_sha256'], 'Pair hash')
    observed = {}
    for row in rows(PAIRS):
        l, r = sorted((row['left'], row['right']))
        require((l, r) not in observed and tasks[l] == tasks[r] == int(row['task']), 'Bad pair')
        observed[l, r] = row
    same = {(l, r) for l, r in itertools.combinations(sorted(ys), 2) if tasks[l] == tasks[r]}
    require(set(observed) == same, 'Incomplete same-task pair list')
    chosen = {p for p in same if int(observed[p]['chosen'])}
    require(Counter(k for p in chosen for k in p) == Counter(ys.keys()), 'Invalid matching')
    viable = sorted(k for k, y in ys.items() if y['NOOP'] == 0 and max(y.values()))
    recover = set(itertools.combinations(viable, 2))
    # A world with no success has all seven actions tied for best.
    best = {k: {a for a, v in y.items() if v == max(y.values())} for k, y in ys.items()}
    details = []
    def fmt(actions):
        return '|'.join(a for a in ACTIONS if a in actions)
    for l, r in sorted(same | recover):
        obs = observed.get((l, r), {})
        details.append(dict(left=l, right=r, left_task=tasks[l], right_task=tasks[r],
                            both_rescuable=int((l, r) in recover), selected=int((l, r) in chosen),
                            exact_current=obs.get('exact', ''), rgb_rmse=obs.get('rgb_rmse', ''),
                            tick_gap=obs.get('tick_gap', ''), best_left=fmt(best[l]),
                            best_right=fmt(best[r]), shared_best=fmt(best[l] & best[r]),
                            disjoint=int(best[l].isdisjoint(best[r]))))
    def counts(pairs):
        nonoverlap = [f'{l}/{r}' for l, r in sorted(pairs) if best[l].isdisjoint(best[r])]
        return dict(n=len(pairs), disjoint=len(nonoverlap), disjoint_pairs=nonoverlap)
    stats = dict(rescuable=counts(recover), same_task_rescuable=counts(same & recover),
                 same_task=counts(same), preselected=counts(chosen),
                 preselected_rescuable=counts(chosen & recover),
                 exact_current_same_task=sum(int(observed[p]['exact']) for p in same),
                 exact_current_preselected=sum(int(observed[p]['exact']) for p in chosen))
    return stats, details


def history_stats(tasks, ys):
    scored = {}
    for row in rows(SCORES):
        if row['scope'] != 'all' or row['menu'] != 'full' or row['seed'] == 'ensemble':
            continue
        model, seed, k = row['model'], int(row['seed']), row['world']
        key = model, seed, k
        require(key not in scored and int(row['task']) == tasks[k], str(key))
        v = np.array([float(row[a]) for a in ACTIONS])
        require(np.isfinite(v).all(), str(key))
        # Same threshold and tie order as devnext/src/shared.py.
        margins = np.round(v - v[0], 10)
        action = ACTIONS[margins.argmax()]
        base, observed = ys[k]['NOOP'], ys[k][action]
        rescue, harm = int(observed > base), int(observed < base)
        require(action == row['choice'] and
                (base, observed, rescue, harm) == tuple(int(row[c]) for c in ('base','success','R','H')),
                'Archived prediction mismatch ' + str(key))
        forced = 'NOOP' if base else ACTIONS[1 + margins[1:].argmax()]
        scored[key] = dict(model=model, seed=seed, world=k, task=tasks[k], native=base,
                           choice=action, success=observed, R=rescue, H=harm,
                           oracle_gate_choice=forced, oracle_gate_R=int(ys[k][forced] > base))
    order = list(itertools.product(MODELS, SEEDS, sorted(ys)))
    require(set(scored) == set(order), 'Expected one held-out choice per model, seed and world')
    fields = ('success', 'R', 'H', 'oracle_gate_R')
    models = {}
    for m in MODELS:
        by_seed = {s: {f: sum(scored[m, s, k][f] for k in ys) for f in fields} for s in SEEDS}
        means = {f: float(np.mean([d[f] for d in by_seed.values()])) for f in fields}
        means['success_rate'] = means['success'] / len(ys)
        models[m] = dict(mean_counts_and_rate=means, by_seed=by_seed)
    # Average paired seed differences within each world. Resample whole tasks.
    world_delta = {k: np.mean([scored['M2', s, k]['success'] - scored['M1', s, k]['success']
                               for s in SEEDS]) for k in ys}
    task_delta = {t: float(np.mean([world_delta[k] for k in ys if tasks[k] == t]))
                  for t in sorted(set(tasks.values()))}
    d = np.array(list(task_delta.values()))
    draws = np.random.default_rng(1729).choice(d, size=(200000, len(d))).mean(axis=1)
    bootstrap = dict(contrast='M2 minus M1', unit='success probability', seed=1729, draws=len(draws),
                     task_deltas=task_delta, mean=float(d.mean()),
                     percentile_95=np.quantile(draws, [0.025, 0.975]).tolist())
    return models, bootstrap, [scored[key] for key in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-raw', action='store_true')
    args = ap.parse_args()
    matrix = read(MATRIX)
    if args.verify_raw:
        verify_raw(matrix)
    tasks, ys = load_panel(matrix)
    summary = panel_stats(tasks, ys)
    summary['pairs'], pairs = pair_stats(tasks, ys)
    summary['history'], summary['paired_task_bootstrap'], decisions = history_stats(tasks, ys)
    summary.update(raw_verified=args.verify_raw, actions=ACTIONS,
                   input_sha256={str(p.relative_to(ROOT)): digest(p) for p in (MATRIX, PAIRS, SCORES)},
                   definitions=[
                       'NOOP 执行原生动作。每个世界每个方向只有一次闭环终局，两个 NOOP 重复只用于校验。',
                       'hindsight 在本批数据中按组选择成功最多的同一个动作，含事后真值，不能视为可部署策略。',
                       '可救指原生失败且至少一个方向成功。最优集合按终局成功定义，七个动作全失败时全部并列。',
                       'M1 当前，M2 真实八步，M3 重复当前八次，M4 打乱前七步。读取留任务预测，三个训练种子等权，不对分数集成。',
                       'R 是救回数，H 是误伤数。oracle_gate_R 让原生成功者继续，原生失败者强制执行评分最高的干预方向。仅用于诊断。',
                       '描述性区间先在每个世界内平均种子差，再对十个任务整簇有放回重采样。未重拟合或校正多重比较。'
                   ])
    save_csv('e1_pairs.csv', pairs)
    save_csv('e1_decisions.csv', decisions)
    result = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (HERE / 'e1_summary.json').write_text(result + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
