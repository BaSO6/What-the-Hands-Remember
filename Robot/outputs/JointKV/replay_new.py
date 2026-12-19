"""26_t06 open-loop counterfactuals. Launch with work/action_sim/.venv/bin/python -B."""
import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import tempfile
from itertools import islice
from pathlib import Path

sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = HERE.parent / 'ActionGeometry'
sys.path.insert(0, str(G))
from action_grid import Grid, NAMES
from audit import BRANCHES, CONTROLS, MANIFEST, require, write_csv
from simulate import err

WORLD = 'cp_kvm_dev31_e1_20261212_26_t06'
MUG = 'left_finger/porcelain_mug_1_main'
XYZ = (31884, 31878, 31885)
PKEYS = ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw', 'finger0', 'finger1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, manifest, paths):
    sums = {p: h for h, p in (line.split('  ', 1) for line in manifest.read_text().splitlines())}
    for path in paths:
        require(sha(path) == sums[path.relative_to(root).as_posix()], f'corrupt input {path.name}')


def read_input(root, repo, design):
    folder, = (root / 'raw/runs').glob(f'e1_dev40_*/{WORLD}')
    source = root / 'raw/runs/preflight/environment.json'
    require(sha(root / 'SHA256SUMS.txt') == MANIFEST, 'unknown archive')
    verify(root, root / 'SHA256SUMS.txt', [
        source, folder/'world.json', folder/'RESULTS.json', folder/'initial_state.npy',
        *folder.glob('*.jsonl')])
    historical = G / f'physics/{WORLD}.json'
    commands = G / 'data/commands.jsonl'
    mug = G / 'results/mug.csv'
    verify(G, G / 'SHA256SUMS', [
        historical, commands, mug, G/'action_grid.py', G/'audit.py', G/'simulate.py',
        G/'mug.py', G/'repro/libero_files.json'])
    lib = json.loads((G / 'repro/libero_files.json').read_text())
    for f, digest in lib['sha256'].items():
        require(sha(repo / f) == digest, f'LIBERO asset mismatch {f}')
    meta = json.loads((folder/'world.json').read_text())
    bddl, = [p for p in (repo/'libero/libero/bddl_files/libero_10').glob('*.bddl')
             if sha(p) == meta['bddl_sha']]
    old = json.loads(historical.read_text())
    t = old['tick']
    require(old['world'] == meta['world'] == WORLD and old['state_1e10'] and
            meta['task'] == 6 and t == json.loads((folder/'RESULTS.json').read_text())['trigger_tick'] == 44,
            'wrong case')
    with (folder / 'A_native.jsonl').open() as f:
        log = [json.loads(line) for line in islice(f, t+5)]
    grid = Grid(json.loads(source.read_text()))
    require(len(log) == t+5 and tuple(log[t]['token_ids'][:3]) == XYZ, 'bad prefix')
    for i, r in enumerate(log):
        require(r['tick'] == i and np.array_equal(grid.decode(r['token_ids'])[1], r['action']),
                'recorded token mismatch')
        if i:
            require(r['state'] == log[i-1]['next_state'], 'discontinuous trace')
    refs = {}
    for r in map(json.loads, commands.read_text().splitlines()):
        if r['world'] == WORLD:
            refs[tuple(r['action'])] = old['responses'][r['id']]
    archived_mug = {}
    with mug.open() as f:
        for r in csv.DictReader(f):
            if r['world'] == WORLD:
                a = log[t]['action'].copy()
                a[3:5] = [float(r['rx']), float(r['ry'])]
                archived_mug[tuple(a), int(r['ms'])] = (
                    int(r['left_mug']), float(r['normal_sum_N']), float(r['max_penetration_m']))
    require(len(refs) == 56 and len(archived_mug) == 845, 'incomplete historical data')
    actions = {}
    with design.open() as f:
        for r in csv.DictReader(f):
            i = int(r['id'])
            tok = tuple(int(r[k]) for k in NAMES)
            require(i not in actions and tok[:3] == XYZ and tok[-1] in (31744, 31872),
                    'wrong id, translation or gripper')
            actions[i] = tuple(grid.decode(tok)[1])
    require(actions and sorted(actions) == list(range(len(actions))) and
            len(set(actions.values())) == len(actions), 'noncontiguous ids or duplicate decoded actions')
    proof = dict(world=WORLD, tick=t, simulator='CPU, ControlEnv, no rendering',
                 policy='first command from design, subsequent commands from A_native at t+1..t+4',
                 sampling_ms=[50,100,150,200,250], versions=old['versions'],
                 mug='instantaneous left finger / porcelain_mug_1_main contact, distance <= 0',
                 hit='either finger / non-robot body, distance <= 0',
                 normal_sum_N='sum over instantaneous left mug contact points only, in newtons',
                 e1_manifest=MANIFEST, libero_commit=lib['commit'], bddl_sha256=meta['bddl_sha'],
                 design_sha256=sha(design), code_sha256=sha(Path(__file__)),
                 historical_sha256=sha(historical), mug_sha256=sha(mug),
                 commands_sha256=sha(commands), log_sha256=sha(folder/'A_native.jsonl'))
    return folder, bddl, meta, t, log, actions, refs, archived_mug, old, proof


def contacts(env, fingers):
    """Re-evaluate force on a copy so contact inspection cannot change future dynamics."""
    import mujoco
    m = env.sim.model
    d = copy.copy(env.sim.data._data)
    mujoco.mj_forward(m._model, d)
    labels = set()
    normal, depth = 0., 0.
    force = np.zeros(6)
    for idx, c in enumerate(d.contact[:d.ncon]):
        if c.dist > 0:
            continue
        for i, j in [(c.geom1, c.geom2), (c.geom2, c.geom1)]:
            if i not in fingers:
                continue
            body = m.body_id2name(m.geom_bodyid[j]) or 'unnamed'
            if body.startswith(('gripper0_', 'robot0_', 'mount0_')):
                continue
            label = fingers[i] + '/' + body
            labels.add(label)
            if label == MUG:
                mujoco.mj_contactForce(m._model, d, idx, force)
                normal += force[0]
                depth = max(depth, -c.dist)
    require(np.isfinite([normal,depth]).all() and normal >= 0, 'invalid contact')
    return sorted(labels), float(normal), float(depth)


def measure(env, folder, t, log, actions, refs, archived_mug, old, proof):
    robot = env.robots[0]
    require(env.env.control_freq == 20 and robot.controller.interpolator_pos is None and
            robot.controller.interpolator_ori is None and
            np.array_equal(robot.controller.output_max, [.05]*3 + [.5]*3), 'unexpected controller')
    fingers = {env.sim.model.geom_name2id(g): k for k in ('left_finger','right_finger')
               for g in robot.gripper.important_geoms[k]}
    for _ in range(10):
        env.step([0,0,0,0,0,0,-1])
    for row in log[:t]:
        env.set_state(np.array(row['state']))
        env.step(row['action'])
    aux = {k:getattr(env.sim.data,k).copy() for k in
           ('ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')}
    clock = {k:getattr(env.env,k) for k in ('timestep','cur_time','done')}
    gripper = robot.gripper.current_action.copy()
    goal = robot.controller.goal_ori.copy()
    state = np.array(log[t]['state'])

    def rollout(i, action, steps=5):
        env.set_state(state)
        for k, v in aux.items():
            getattr(env.sim.data, k)[:] = v
        for k, v in clock.items():
            setattr(env.env, k, v)
        robot.gripper.current_action = gripper.copy()
        robot.controller.goal_ori = goal.copy()
        require(np.array_equal(env.get_sim_state(), state), 'trigger reset mismatch')
        rows = []
        digest = hashlib.sha256()
        for step in range(steps):
            cmd = list(action) if not step else log[t+step]['action']
            obs, _, done, _ = env.step(cmd)
            require(not done, 'unexpected termination')
            s = env.get_sim_state().copy()
            p = np.concatenate([obs['robot0_'+k] for k in ('eef_pos','eef_quat','gripper_qpos')])
            require(np.isfinite(s).all() and np.isfinite(p).all(), 'invalid physics')
            labels, normal, depth = contacts(env, fingers)
            ms = 50*(step+1)
            row = dict(id=i, ms=ms, mug=int(MUG in labels), hit=int(bool(labels)),
                       normal_sum_N=normal, max_penetration_m=depth,
                       **dict(zip(PKEYS, p)), touch='|'.join(labels))
            rows.append(row)
            digest.update(s.tobytes())
            digest.update(p.tobytes())
            digest.update(json.dumps(row, allow_nan=False).encode())
            if not step:
                s0, p0, c0 = s, p, labels
        return rows, digest.hexdigest(), s0, p0, c0

    controls = {}
    for name in ('A_native', *BRANCHES, *CONTROLS):
        with (folder / (name+'.jsonl')).open() as f:
            row, after = (json.loads(x) for x in islice(f, t, t+2))
        require(np.array_equal(row['state'], state) and not row['success'], 'control state')
        _, sig, s, p, _ = rollout(-1, row['action'], 1)
        controls[name] = err(s, p, row['next_state'], after['proprio'])
        if name == 'A_native':
            base = sig
        if name in CONTROLS:
            require(sig == base, 'control repeat mismatch')
    worst = np.max(list(controls.values()), axis=0)
    require(np.max(worst) <= 1e-10, f'strict controls failed {worst}')
    proof.update(controls=controls, worst=worst.tolist(), strict_1e10=True,
                 prior_control_errors_exact=controls == old['errors'], reset_and_repeats_exact=True)
    print('Strict control errors', worst, flush=True)
    out, signatures, overlap1, overlap5 = [], {}, [], []
    for i in sorted(actions):
        a = actions[i]
        rows, signatures[i], _, p, c = rollout(i, a)
        if a in refs:
            ref = refs[a]
            require(np.array_equal(p, ref['proprio']) and c == ref['touch'] and not ref['done'],
                    f'one-step archive differs id={i}')
            overlap1.append(i)
        if (a, 50) in archived_mug:
            for r in rows:
                expected = archived_mug[a, r['ms']]
                require((r['mug'], r['normal_sum_N'], r['max_penetration_m']) == expected,
                        f'mug archive differs id={i} ms={r["ms"]}')
            overlap5.append(i)
        out.extend(rows)
        if (i+1) % 50 == 0:
            print('Commands', i+1, '/', len(actions), flush=True)
    require(overlap1 and overlap5, 'expected archived anchors')
    print('Archive exact overlaps', len(overlap1), len(overlap5), flush=True)
    for n, i in enumerate(sorted(actions, reverse=True), start=1):
        require(rollout(i, actions[i])[1] == signatures[i], f'reverse drift id={i}')
        if n % 100 == 0:
            print('Reversed', n, '/', len(actions), flush=True)
    proof.update(commands=len(actions), observations=len(out), reverse_all_steps_exact=True,
                 one_step_exact_ids=overlap1, five_step_mug_exact_ids=overlap5,
                 n_one_step_exact=len(overlap1), n_five_step_mug_exact=len(overlap5),
                 counts={ms:{k:sum(r[k] for r in out if r['ms']==ms) for k in ('mug','hit')}
                         for ms in proof['sampling_ms']})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, default=ROOT/'work/e1')
    ap.add_argument('--libero', type=Path, default=ROOT/'work/action_sim')
    ap.add_argument('--design', type=Path, default=HERE/'high/design.csv')
    ap.add_argument('--output', type=Path, default=HERE/'high')
    args = ap.parse_args()
    repo = args.libero.resolve()
    out = args.output
    csv_path, receipt = out/'physics.csv', out/'physics_checks.json'
    require(not csv_path.exists() and not receipt.exists(), 'use a fresh output path')
    inputs = read_input(args.archive, repo, args.design)
    folder, bddl, meta, t, log, actions, refs, archived_mug, old, proof = inputs
    require(all(importlib.metadata.version(k) == v for k,v in old['versions'].items()),
            'different simulator package versions')
    print(WORLD, 't =', t, 'commands =', len(actions), proof['versions'], flush=True)
    base = repo/'libero/libero'
    sys.path.insert(0, str(repo))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(LIBERO_CONFIG_PATH=tmp,MPLCONFIGDIR=tmp,NUMBA_CACHE_DIR=str(repo/'numba'))
        (Path(tmp)/'config.yaml').write_text(json.dumps(dict(
            benchmark_root=str(base), bddl_files=str(base/'bddl_files'), assets=str(base/'assets'))))
        from libero.libero.envs.env_wrapper import ControlEnv
        require(Path(sys.modules['libero.libero.envs.env_wrapper'].__file__).resolve().is_relative_to(repo),
                'wrong LIBERO module')
        seed = meta['seed']
        random.seed(seed)
        np.random.seed(seed)
        env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=False,
                         use_camera_obs=False)
        try:
            random.seed(seed)
            np.random.seed(seed)
            env.seed(seed)
            env.reset()
            require(np.array_equal(env.get_sim_state(),np.load(folder/'initial_state.npy')),'initial state')
            rows = measure(env, folder, t, log, actions, refs, archived_mug, old, proof)
        finally:
            env.close()
    require(sha(args.design)==proof['design_sha256'], 'design changed during run')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, rows)
    proof['physics_sha256'] = sha(csv_path)
    with receipt.open('x') as f:
        json.dump(proof, f, indent=2, allow_nan=False)
    print('Validated', len(rows), 'observations', proof['counts'], flush=True)


if __name__ == '__main__':
    main()
