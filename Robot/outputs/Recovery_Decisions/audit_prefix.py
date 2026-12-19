#!/usr/bin/env python3
"""Recount paired controller outcomes and find development-only replay cases.

Run with Python 3.9+ from any working directory. Uses the standard library only.
The two exported files are written next to this script. No simulator is run.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'ACL_KV_20261215' / 'formal' / 'closed_raw.zip'
SHA256 = 'f0a97b73a0c50ca4d6f82feb371af0f1ea791ece9e34734c39281e66eac8b357'
ARMS = ('full', 'KVQuant3', 'WF3', 'Correct3')
SUITES = ('spatial', 'object', 'goal', '10')
# Clock reversal documented in formal/RESULTS_ZH.md and the mid/late NPZ clock fields.
# The closed-loop history does not itself contain the simulator clock.
CLOCK_EXCLUSIONS = {'10_5_18'}
CHECKPOINTS = (40, 80)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def episodes():
    digest = hashlib.sha256()
    with ARCHIVE.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    require(digest.hexdigest() == SHA256, 'Unexpected closed_raw.zip SHA-256')
    with ZipFile(ARCHIVE) as z:
        manifest = {}
        for line in z.read('files.sha').decode().splitlines():
            checksum, name = line.split('  ', 1)
            manifest[name] = checksum
        paths = [p for p in z.namelist() if '/closed/' in p or '/extra_closed/' in p]
        batches = {Path(p).stem: p for p in paths if p.endswith('.json')}
        require(len(paths) == len(batches) == 800, 'Missing or duplicate batch IDs')
        for suite, task, group in itertools.product(SUITES, range(10), range(5)):
            data = {}
            for arm in ARMS:
                name = batches[f'{suite}_{task}_{group}_{arm}']
                raw = z.read(name)
                require(hashlib.sha256(raw).hexdigest() == manifest[name], name)
                d = data[arm] = json.loads(raw)
                require((d['suite'], int(d['task']), int(d['group']), d['method'])
                        == (suite, task, group, arm), name)
                for field in ('init', 'states', 'language'):
                    require(d[field] == data['full'][field], f'{field} mismatch in {name}')
                require(len(d['history']) == len(d['init']) == 10, name)
            for j in range(10):
                index = 10 * group + j
                uid = f'{suite}_{task}_{index:02d}'
                require(data['full']['init'][j][0] == index, uid)
                histories = {a: data[a]['history'][j] for a in ARMS}
                for a, h in histories.items():
                    require(len(h) == data[a]['steps'][j] and len(h) >= 5, uid)
                    require(not any(step[3] for step in h[:-1]), uid)
                    require(bool(h[-1][3]) == data[a]['success'][j], uid)
                yield uid, suite, task, index, histories


def pair_summary():
    return dict(starts=0, different_outcomes=0, WF3_only=0, Correct3_only=0,
                both_succeeded=0, both_failed=0)


def main():
    successes = dict.fromkeys(ARMS, 0)
    agree = dict.fromkeys(ARMS[1:], 0)
    pairs = {k: pair_summary() for k in ('both_match_BF16', 'WF3_equals_Correct3')}
    checks = {n: dict(eligible_BF16=0, BF16_with_no_next_step=0, matched_starts=0,
                      matched_by_arm=dict.fromkeys(ARMS[1:], 0), different_outcomes=0,
                      BF16_failed_other_succeeded=0, BF16_succeeded_other_failed=0)
              for n in CHECKPOINTS}
    tasks = {n: set() for n in CHECKPOINTS}
    candidates = []
    total = alternative_success = 0
    for uid, suite, task, index, hist in episodes():
        total += 1
        outcome = {a: int(bool(h[-1][3])) for a, h in hist.items()}
        alternative_success += int(not outcome['full'] and any(outcome.values()))
        commands = {a: [step[1] for step in h[:5]] for a, h in hist.items()}
        for a in ARMS:
            successes[a] += outcome[a]
            if a != 'full':
                agree[a] += int(commands[a] == commands['full'])
        if commands['WF3'] == commands['Correct3']:
            w, c = outcome['WF3'], outcome['Correct3']
            category = (('both_failed', 'Correct3_only'), ('WF3_only', 'both_succeeded'))[w][c]
            for label, r in pairs.items():
                if label == 'both_match_BF16' and commands['WF3'] != commands['full']:
                    continue
                r['starts'] += 1
                r['different_outcomes'] += int(w != c)
                r[category] += 1
        if uid in CLOCK_EXCLUSIONS:
            continue
        for n, r in checks.items():
            base = hist['full']
            if len(base) <= n:
                r['BF16_with_no_next_step'] += 1
                continue
            r['eligible_BF16'] += 1
            matched = [a for a in ARMS[1:] if len(hist[a]) > n and
                       all(hist[a][k][1:5] == base[k][1:5] for k in range(n))]
            if not matched:
                continue
            tasks[n].add((suite, task))
            r['matched_starts'] += 1
            for a in matched:
                r['matched_by_arm'][a] += 1
            different = [a for a in matched if outcome[a] != outcome['full']]
            if not different:
                continue
            direction = ('BF16_succeeded_other_failed' if outcome['full']
                         else 'BF16_failed_other_succeeded')
            r['different_outcomes'] += 1
            r[direction] += 1
            candidates.append(dict(split='development_only', uid=uid, suite=suite, task=task,
                                   initial_index=index, checkpoint_step=n, direction=direction,
                                   BF16_success=outcome['full'], matching_arms='|'.join(matched),
                                   disagreeing_arms='|'.join(different)))
    require(total == 2000, 'Expected 2,000 paired starts')
    for n, r in checks.items():
        r['matched_tasks'] = len(tasks[n])
    failures = total - successes['full']
    result = dict(
        archive='outputs/ACL_KV_20261215/formal/closed_raw.zip', sha256=SHA256,
        paired_starts=total, episodes=total * len(ARMS), successes=successes,
        BF16_failures=failures, BF16_failed_other_arm_from_start_succeeded=alternative_success,
        all_four_failed=failures - alternative_success,
        first_five_command_matches_BF16=agree, first_five_pairs=pairs, checkpoints=checks,
        candidate_checkpoint_rows=len(candidates),
        candidate_unique_starts=len({x['uid'] for x in candidates}),
        definitions=[
            'full 为 BF16。每个 uid 是套件、任务和两位初态编号的组合。成功取最后一步 done。',
            'history 每步依次为 token 编号、七维指令、奖励、done、末端 xyz。',
            '前五步用全部 2,000 个起点，只比较七维指令逐项相等。结局比较均为 WF3 对 Correct3。',
            '40/80 步均排除 ' + ', '.join(sorted(CLOCK_EXCLUSIONS)) +
            ' 的已知时钟回退（依据 formal/RESULTS_ZH.md）。只纳入两条轨迹在该步后均有下一步的配对。',
            '中途匹配要求与 BF16 前 n 步的指令、奖励、done 和末端 xyz 逐项完全相等，不比较 token 编号。',
            '每个时点每个起点最多计一次，分方法计数允许重叠。方向由 BF16 与至少一条匹配轨迹的最终成败确定。',
            'CSV 仅列事后筛选的结局分歧样本，用于开发。两个时点可能来自同一起点，不能当作独立样本。',
            '相同记录前缀不能验证全部模拟器与控制器状态相同。控制器从起点即已指定，未执行中途恢复动作。'
            '这些数据无法估计恢复成功率、纠错因果效应或恢复策略上限。'
        ])
    with (HERE / 'prefix_candidates.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    out = json.dumps(result, ensure_ascii=False, indent=2)
    (HERE / 'prefix_summary.json').write_text(out + '\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
