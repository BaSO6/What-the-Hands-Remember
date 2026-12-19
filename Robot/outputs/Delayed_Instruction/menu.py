"""Enumerate delayed action restrictions on recorded E1 LIBERO-Long outcomes.

Python 3.9+, standard library only. Run from any working directory.
For each permitted menu, compare two hindsight ceilings. The decoder can
distinguish either each world or only the preselected pair containing it.
The pair assignment stays fixed before the menu is revealed.
"""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
ACTIONS = ['NOOP', 'X_POS', 'X_NEG', 'Y_POS', 'Y_NEG', 'Z_POS', 'Z_NEG']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_panel():
    raw = (OUT / 'long.json').read_bytes()
    d = json.loads(raw)
    y, pairs = d['y'], d['pairs']
    check(d['menu'] == ACTIONS, 'Unexpected action order')
    check(len(y) == 40 and len(pairs) == 20, 'Expected forty worlds in twenty pairs')
    check(all(len(w) == 7 and all(type(v) is int and v in (0, 1) for v in w)
              for w in y.values()), 'Expected binary terminal outcomes')
    check(all(len(p) == 2 and p[0].split('_')[-1] == p[1].split('_')[-1]
              for p in pairs), 'Each pair must have two worlds from one task')
    check(sorted(itertools.chain.from_iterable(pairs)) == sorted(y), 'Pairs must partition worlds')
    check(Counter(k.split('_')[-1] for k in y) == {f't{i:02d}': 4 for i in range(10)},
          'Expected ten tasks with four worlds each')
    return y, pairs, hashlib.sha256(raw).hexdigest()


def compare(y, left, right, excluded):
    permitted = [i for i, a in enumerate(ACTIONS) if a != excluded]
    x, z = y[left], y[right]
    best_x = max(x[i] for i in permitted)
    best_z = max(z[i] for i in permitted)
    joint = max(x[i] + z[i] for i in permitted)
    individual = best_x + best_z
    shared = [i for i in permitted if x[i] == best_x and z[i] == best_z]
    check((individual > joint) == (not shared), 'Optimal set comparison failed')

    def names(indices):
        return '|'.join(ACTIONS[i] for i in indices)

    return dict(excluded=excluded, left=left, right=right,
                noop_left=x[0], noop_right=z[0],
                winning_left=names(i for i in permitted if x[i]),
                winning_right=names(i for i in permitted if z[i]),
                shared_optimal=names(shared),
                best_pair_choices=names(i for i in permitted if x[i]+z[i] == joint),
                world_successes=individual, pair_successes=joint, lost=individual-joint)


def totals(rows):
    world = sum(r['world_successes'] for r in rows)
    pair = sum(r['pair_successes'] for r in rows)
    n = 2 * len(rows)
    return dict(world_menu_cells=n, world_successes=world, pair_successes=pair,
                lost=world-pair, world_rate=world/n, pair_rate=pair/n, loss_pp=100*(world-pair)/n)


def main():
    y, pairs, sha = read_panel()
    menus = ['NONE'] + ACTIONS[1:]
    detail = [compare(y, l, r, m) for m in menus for l, r in pairs]
    check(len({(r['excluded'], r['left'], r['right']) for r in detail}) == 20*7,
          'Expected all pair and menu combinations')
    by_menu = {m: totals([r for r in detail if r['excluded'] == m]) for m in menus}
    conflicts = [r for r in detail if r['lost']]
    example = [r for r in detail if {r['left'], r['right']} == {'12_t02', '22_t02'}
               and r['excluded'] in ('NONE', 'Z_NEG')]
    check(len(example) == 2 and all(r['noop_left'] == r['noop_right'] == 0 for r in example),
          'Example must be an original pair with two native failures')
    check(example[0]['shared_optimal'] == 'Z_NEG' and example[1]['lost'] == 1,
          'Unexpected optimal action sets in the example')
    answer = dict(
        long_json_sha256=sha, worlds=len(y), pairs=len(pairs), menus=len(menus),
        by_excluded_action=by_menu, all_equal_weight=totals(detail), conflicts=conflicts,
        equal_weight_example=dict(rows=example, summary=totals(example)),
        definitions=[
            'NONE 允许全部七个动作。其余菜单各禁用一个方向，均允许 NOOP 继续原策略。',
            '写入时固定近邻配对。揭示菜单后，逐世界上限允许分辨每个世界，合并上限仅按近邻对和菜单选一次动作。',
            'winning 列仅列成功动作。若所有动作都失败，则所有可选动作均为并列最优。shared_optimal 为最优集合交集。',
            '总体统计对四十个世界和七种菜单分别等权。案例对两个世界和两种菜单分别等权，loss_pp 以百分点计。'
        ],
        limitations=[
            '结果来自旧分叉的单次终局。禁用动作只限制选择，不改变其余动作的终局。没有重新运行仿真或测试新的语言目标。',
            '两种上限都使用事后终局。近邻当前观测并不相同。若决策时还有区分同对世界的输入，合并上限不再适用。',
            '等权为分析设定。案例经事后筛选，同一世界在不同菜单重复计入，不能视为独立试验。'
        ])
    with (OUT / 'menu.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    (OUT / 'menu_summary.json').write_text(
        json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
