"""Recompute the frozen E1 DEV panel from its saved trajectories."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


DIRECTIONS = ('X_POS', 'X_NEG', 'Y_POS', 'Y_NEG', 'Z_POS', 'Z_NEG')
PATHS = ('NOOP', 'NOOP_REPEAT', *DIRECTIONS)
EXACT_FIELDS = ('tick', 'physical_step', 'raw_camera_sha', 'image_sha',
                'input_ids_sha', 'pixel_tensor_sha', 'token_ids')


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_json(path):
    return json.loads(path.read_text())


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(str((array.shape, array.dtype.str)).encode() + array.tobytes()).hexdigest()


def load_trace(path, config):
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    require(0 < len(rows) <= config['max_policy_steps'], str(path))
    require(rows[-1]['success'] or len(rows) == config['max_policy_steps'], f'nonterminal {path}')
    for tick, row in enumerate(rows):
        require((row['tick'], row['physical_step']) == (tick, tick + config['warmup_steps']), f'clock {path}:{tick}')
        require(not row['success'] or tick == len(rows) - 1, f'early termination {path}:{tick}')
    return rows


def compare(reference, trajectory, length, config, label):
    require(len(reference) >= length and len(trajectory) >= length, f'prefix length {label}')
    for left, right in zip(reference[:length], trajectory[:length]):
        tick = left['tick']
        for key in (*EXACT_FIELDS, 'success'):
            require(left[key] == right[key], f'{label} tick {tick} {key}')
        for key in ('state', 'next_state', 'proprio', 'raw_action', 'action'):
            atol = config['action_atol'] if 'action' in key else config['state_atol']
            require(np.allclose(left[key], right[key], atol=atol, rtol=0), f'{label} tick {tick} {key}')


def audit_world(folder, expected, config):
    result = read_json(folder / 'RESULTS.json')
    world = read_json(folder / 'world.json')
    for key in ('world', 'task', 'seed'):
        require(result[key] == world[key] == expected[key], f'world metadata {folder} {key}')
    require(result['protocol'] == 'p0_native_return', f'protocol {folder}')
    require(world['initial_sha'] == array_sha(np.load(folder / 'initial_state.npy', allow_pickle=False)), f'initial state {folder}')
    baseline = load_trace(folder / 'A_native.jsonl', config)
    with np.load(folder / 'A_native_external_history.npz', allow_pickle=False) as history:
        images = history['images']
        require(len(images) == len(baseline), f'baseline frame count {folder}')
        for row, frame in zip(baseline, images):
            require(row['image_sha'] == array_sha(frame), f'baseline frame {folder}:{row["tick"]}')
    y0 = int(baseline[-1]['success'])
    require(y0 == result['y0'], f'baseline label {folder}')
    trigger = next((tick for tick in range(14, min(100, len(baseline)), 5)
                    if tick == 99 or np.ptp([r['action'][-1] for r in baseline[tick-10:tick]]) >= .8), None)
    require(trigger == result['trigger_tick'] and trigger is not None, f'trigger {folder}')
    menu = read_json(folder / 'menu.json')
    require(menu['action_ids'] == ['NOOP', *DIRECTIONS] and all(menu['feasible']), f'menu {folder}')
    recorded = {branch['candidate']: branch for branch in result['branches']}
    require(len(result['branches']) == len(PATHS) and set(recorded) == set(PATHS), f'branch set {folder}')
    expected_traces = {'A_native', *PATHS}
    require({p.stem for p in folder.glob('*.jsonl')} == expected_traces, f'trace set {folder}')
    warmup = config['warmup_steps']
    costs = {'A_native': dict(policy_calls=len(baseline), physical_steps=warmup + len(baseline),
                              policy_seconds=sum(r['policy_seconds'] for r in baseline))}
    outcomes = {}
    for name in PATHS:
        branch = recorded[name]
        trace = load_trace(folder / (name + '.jsonl'), config)
        label = f'{world["world"]}/{name}'
        noop = name in ('NOOP', 'NOOP_REPEAT')
        comparison_length = len(baseline) if noop else trigger
        receipt = read_json(folder / (name + '_integrity.json'))
        require(receipt['pass'] and receipt['length_a'] == receipt['length_b'] == comparison_length, f'receipt {label}')
        if noop:
            require(len(trace) == len(baseline), f'NOOP length {label}')
        compare(baseline, trace, comparison_length, config, label)
        # The pulse tick itself must share the observation, pre-state and nominal model decision.
        for key in EXACT_FIELDS:
            require(trace[trigger][key] == baseline[trigger][key], f'branch tick {label} {key}')
        for key in ('state', 'proprio', 'raw_action'):
            atol = config['action_atol'] if key == 'raw_action' else config['state_atol']
            require(np.allclose(trace[trigger][key], baseline[trigger][key], atol=atol, rtol=0), f'branch tick {label} {key}')
        index = 0 if noop else 1 + DIRECTIONS.index(name)
        require(branch['index'] == index and trace[trigger]['action'] == menu['commanded'][index] == branch['executed_action'], f'pulse action {label}')
        if trigger + 1 < len(trace):
            displacement = np.subtract(trace[trigger + 1]['proprio'][:3], trace[trigger]['proprio'][:3])
            require(np.array_equal(displacement, branch['eef_delta']), f'pulse displacement {label}')
        success = int(trace[-1]['success'])
        rescue = (1-y0) * success
        harm = y0 * (1-success)
        utility = rescue - 2 * harm
        require((success, rescue, harm, utility) == tuple(branch[key] for key in ('success','rescue','harm','utility')), f'branch outcome {label}')
        require(len(trace) == branch['policy_calls'] and warmup + len(trace) == branch['physical_steps'], f'branch cost {label}')
        outcomes[name] = dict(success=success, R=rescue, H=harm, U=utility)
        costs[name] = dict(policy_calls=len(trace), physical_steps=warmup + len(trace),
                           policy_seconds=sum(r['policy_seconds'] for r in trace))
    require(result['policy_calls_total'] == sum(c['policy_calls'] for c in costs.values()), f'world cost {folder}')
    require(result['rescue_opportunity'] == any(row['R'] for row in outcomes.values()), f'rescue opportunity {folder}')
    require(result['harm_opportunity'] == any(row['H'] for row in outcomes.values()), f'harm opportunity {folder}')
    return dict(**expected, y0=y0, trigger_tick=trigger, outcomes=outcomes, costs=costs)


def summarize(worlds):
    n = len(worlds)
    baseline = sum(w['y0'] for w in worlds)
    rescue_worlds = [w['world'] for w in worlds if any(w['outcomes'][d]['R'] for d in DIRECTIONS)]
    harm_worlds = [w['world'] for w in worlds if any(w['outcomes'][d]['H'] for d in DIRECTIONS)]
    directions = {}
    for direction in DIRECTIONS:
        rescues = [w['world'] for w in worlds if w['outcomes'][direction]['R']]
        harms = [w['world'] for w in worlds if w['outcomes'][direction]['H']]
        missed = [dict(world=w['world'], winning_directions=[d for d in DIRECTIONS if w['outcomes'][d]['R']])
                  for w in worlds if w['world'] in rescue_worlds and w['world'] not in rescues]
        directions[direction] = dict(R=len(rescues), H=len(harms), U=len(rescues)-2*len(harms),
                                     success=baseline+len(rescues)-len(harms), rescue_worlds=rescues,
                                     harm_worlds=harms, perfect_veto_U=len(rescues),
                                     veto_gain_U=2*len(harms), missed_rescue_worlds=missed)
    mandatory_noop = [w['world'] for w in worlds if all(w['outcomes'][d]['H'] for d in DIRECTIONS)]
    costs = {name: {key: sum(w['costs'][name][key] for w in worlds)
                    for key in ('policy_calls','physical_steps','policy_seconds')}
             for name in ('A_native', *PATHS)}
    return dict(worlds=n, task_counts=dict(Counter(w['task'] for w in worlds)), baseline_success=baseline,
                candidate_results=directions, rescue_worlds=rescue_worlds, harm_worlds=harm_worlds,
                oracle=dict(R=len(rescue_worlds), H=0, U=len(rescue_worlds), success=baseline+len(rescue_worlds)),
                best_direction_by_U=max(directions,key=lambda d: directions[d]['U']),
                best_direction_by_success=max(directions,key=lambda d: directions[d]['success']),
                best_fixed_including_NOOP=max(('NOOP', *DIRECTIONS),key=lambda d: directions.get(d, {}).get('U', 0)),
                best_direction_with_perfect_veto=max(directions,key=lambda d:directions[d]['perfect_veto_U']),
                mandatory_noop_worlds=mandatory_noop, costs_by_path=costs,
                total_cost={k: sum(row[k] for row in costs.values()) for k in costs['A_native']})


def short(world):
    return world[-6:]


def report(summary, shards):
    n = summary['worlds']
    base = summary['baseline_success']
    oracle = summary['oracle']
    best = summary['best_direction_by_U']
    veto = summary['best_direction_with_perfect_veto']
    candidate = summary['candidate_results']
    costs = summary['total_cost']
    shard_hours = ', '.join(f"{status['elapsed_seconds'] / 3600:.3f}" for status in shards)
    lines = ['# E1 冻结开发集完整复算', '',
             f'{n} 个世界覆盖 10 个任务，每个任务 4 个世界。原生成功 {base}/{n}，'
             f'可救世界 {oracle["R"]}，存在误伤机会的世界 {len(summary["harm_worlds"])}。', '',
             '| 固定方向 | 成功 | 救援 | 误伤 | R−2H | 理想否决后 R−2H |',
             '|---|---:|---:|---:|---:|---:|']
    for name, row in candidate.items():
        lines.append(f'| {name} | {row["success"]}/{n} | {row["R"]} | {row["H"]} | {row["U"]} | {row["perfect_veto_U"]} |')
    lines += ['', f'固定方向效用最高的是 {best}。允许 NOOP 时，最优固定规则为 {summary["best_fixed_including_NOOP"]}。'
              f'配对终局 Oracle 可达 {oracle["success"]}/{n}，效用 {oracle["U"]}，是已测菜单的事后上限。', '',
              f'仅对 {veto} 做理想否决，可保留 {candidate[veto]["R"]} 次救援并避免 {candidate[veto]["H"]} 次误伤。'
              f'其效用由 {candidate[veto]["U"]} 升至 {candidate[veto]["perfect_veto_U"]}。'
              '否决使用事后真值，部署前可识别性仍待检验。', '',
              '达到完整 Oracle 须额外改选以下方向。']
    for miss in candidate[veto]['missed_rescue_worlds']:
        lines.append(f'- {short(miss["world"])} 可由 {", ".join(miss["winning_directions"])} 救回。')
    mandatory = ', '.join(map(short, summary['mandatory_noop_worlds'])) or '无'
    lines += ['', f'六个方向都会误伤、必须保留 NOOP 才能维持成功的世界为 {mandatory}。', '',
              '各方向逐世界救援与误伤明细见 SUMMARY.json，完整终局和代价矩阵见 WORLD_MATRIX.json。', '',
              f'360 条终局轨迹合计 {costs["policy_calls"]:,} 次策略调用，{costs["physical_steps"]:,} 个物理步，'
              f'模型推理计时累计 {costs["policy_seconds"]/3600:.3f} 小时。推理计时为所有轨迹相加，含并行轨迹，'
              '与墙钟耗时的口径不同。物理步含每条轨迹的 10 步暖机。', '',
              f'三个分片记录的执行时长分别为 {shard_hours} 小时，按分片分别计时。', '',
              '逐步重算了 80 条 NOOP 终局对照与 240 条干预前缀，并核验分叉点的输入和原始动作。'
              '基线 NPZ 的每一帧与对应轨迹图像 SHA256 匹配。候选分支保存逐步状态、动作、token 和图像哈希，'
              '完整像素只在原生基线保存。冻结配置与运行代码均纳入归档。', '',
              '复算方式是在解压后的目录运行 `python raw/e1_final_audit.py raw ./recomputed`，需要 NumPy。'
              '数据范围限本轮 E1 开发集及其 E0 验收收据。400 世界盲测保持封存。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--zip', action='store_true')
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    freeze, config = read_json(root/'E1_FREEZE.json'), read_json(root/'config.json')
    require(len(freeze['worlds']) == 40, 'frozen panel size')
    for name, sha in freeze['code_sha256'].items():
        require(file_sha(root/name) == sha, f'frozen code SHA {name}')
    queue = read_json(root/'E1_QUEUE.json')
    require(len(queue) == 2 and all(worker['returncode'] == 0 for worker in queue), 'E1 queue incomplete')
    runs = sorted((root/'runs').glob('e1_dev40_*'))
    require(len(runs) == 3, 'run count')
    folders = {}
    statuses = []
    for run in runs:
        require(read_json(run/'config.json') == freeze, f'run freeze {run}')
        status = read_json(run/'STATUS.json')
        require(status['status'] == 'complete', f'run incomplete {run}')
        statuses.append(status)
        result_index = read_json(run/'RESULTS.json')
        require(len(result_index) == status['completed_worlds'], f'result count {run}')
        for entry in result_index:
            key = entry['world']
            require(key not in folders and read_json(run/key/'RESULTS.json') == entry, f'world index {key}')
            folders[key] = run / key
    require(set(folders) == {w['world'] for w in freeze['worlds']}, 'worlds differ from frozen panel')
    worlds = [audit_world(folders[w['world']], w, config) for w in freeze['worlds']]
    summary = summarize(worlds)
    for key in ('policy_calls', 'physical_steps'):
        require(summary['total_cost'][key] == sum(s[key] for s in statuses), f'shard totals {key}')
    summary.update(shards=statuses, integrity=dict(noop_trajectories=80, candidate_prefixes=240,
                   branch_tick_inputs_checked=320, baseline_frame_hashes=summary['costs_by_path']['A_native']['policy_calls'],
                   frozen_config_sha256=file_sha(root/'E1_FREEZE.json')))
    output.mkdir(parents=True, exist_ok=False)
    (output/'SUMMARY.json').write_text(json.dumps(summary, indent=2))
    (output/'WORLD_MATRIX.json').write_text(json.dumps(worlds, indent=2))
    (output/'ANALYSIS_ZH.md').write_text(report(summary,statuses))
    if args.zip:
        files = sorted(p for p in root.iterdir() if p.is_file() and
                       (p.suffix in ('.py','.sh','.json','.txt') or (p.suffix == '.log' and p.name.startswith('e1'))))
        files += sorted(p for run in runs for p in run.rglob('*') if p.is_file())
        for path in sorted((root/'runs').glob('e0_*r4*')):
            files += sorted(p for p in path.rglob('*.json') if p.name in
                            ('STATUS.json','integrity.json','config.json','code_sha.json','split_manifest.json','world.json'))
        files += sorted((root/'runs'/'preflight').glob('*.json'))
        files += sorted((root/'libero_config').glob('*.yaml'))
        source_files = {f'raw/{p.relative_to(root)}': p for p in files}
        require(len(source_files) == len(files), 'duplicate archive path')
        entries = {**source_files, **{p.name:p for p in sorted(output.iterdir())}}
        hashes = {name: file_sha(path) for name, path in entries.items()}
        with zipfile.ZipFile(output.with_suffix('.zip'), 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, path in entries.items():
                compression = zipfile.ZIP_STORED if path.suffix == '.npz' else zipfile.ZIP_DEFLATED
                archive.write(path, name, compress_type=compression)
            archive.writestr('SHA256SUMS.txt', ''.join(f'{sha}  {name}\n' for name, sha in sorted(hashes.items())))
        archive = output.with_suffix('.zip')
        print(json.dumps(dict(path=str(archive), bytes=archive.stat().st_size, sha256=file_sha(archive),
                              files=len(entries)+1)))


if __name__ == '__main__':
    main()
