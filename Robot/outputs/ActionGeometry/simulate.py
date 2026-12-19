"""Local one-step LIBERO physics pilot, with matched controls. No VLA calls."""
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from itertools import islice
from collections import defaultdict

import numpy as np

from action_grid import Grid
from audit import MANIFEST, BRANCHES, CONTROLS, require, quat_angle

# Exploratory local criteria, separate from the older E1 threshold.
LIMITS = np.array([1e-4, 1e-7, 1e-6, 1e-7])  # state inf, position L2, angle, fingers L2


def err(s, p, s_ref, ref):
    return [float(np.max(np.abs(s-s_ref))), float(np.linalg.norm(p[:3]-ref[:3])),
            float(quat_angle(p[3:7],ref[3:7])), float(np.linalg.norm(p[7:]-ref[7:]))]


def contacts(env):
    """Active finger contacts with non-robot bodies at end-of-step qpos."""
    env.sim.forward()
    m, d = env.sim.model, env.sim.data
    labels = set()
    fingers = env.robots[0].gripper.important_geoms
    sides = {m.geom_name2id(g):k for k in ('left_finger','right_finger') for g in fingers[k]}
    for c in d.contact[:d.ncon]:
        if c.dist > 0:
            continue
        for a,b in [(c.geom1,c.geom2),(c.geom2,c.geom1)]:
            if a in sides:
                target = m.body_id2name(m.geom_bodyid[b]) or 'unnamed'
                if not target.startswith(('gripper0_', 'robot0_', 'mount0_')):
                    labels.add(sides[a] + '/' + target)
    return sorted(labels)


def replay(env, folder, commands, grid):
    t = commands[0]["tick"]
    with (folder/'A_native.jsonl').open() as f:
        prefix = [json.loads(x) for x in islice(f,t+1)]
    require(commands[0]['token_ids'] == prefix[t]['token_ids'], 'wrong reference prefix')
    require(all(c['tick']==t and np.array_equal(grid.decode(c['token_ids'])[1],c['action'])
                for c in commands), 'bad command')
    for _ in range(10):
        env.step([0,0,0,0,0,0,-1])
    for r in prefix[:t]:
        env.set_state(np.array(r['state']))
        env.step(r['action'])
    state = np.array(prefix[t]['state'])
    robot = env.robots[0]
    aux = {k:getattr(env.sim.data,k).copy() for k in
           ('ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')}
    gripper = robot.gripper.current_action.copy()
    goal = robot.controller.goal_ori.copy()
    clock = {k:getattr(env.env,k) for k in ('timestep','cur_time','done')}
    require(np.array_equal(robot.controller.output_max, [.05]*3+[.5]*3), 'unexpected OSC_POSE')
    require(robot.controller.interpolator_pos is robot.controller.interpolator_ori is None,
            "unexpected interpolation")

    def step(action, cold=False):
        env.set_state(state)
        for k,v in aux.items():
            getattr(env.sim.data,k)[:] = v
        if cold:
            env.sim.data.qacc_warmstart[:] = 0
        for k,v in clock.items():
            setattr(env.env,k,v)
        robot.gripper.current_action = gripper.copy()
        robot.controller.goal_ori = goal.copy()
        require(np.array_equal(env.get_sim_state(), state), 'trigger state reset')
        obs,_,done,_ = env.step(list(action))
        s = env.get_sim_state().copy()
        p = np.concatenate([obs['robot0_'+k] for k in ('eef_pos','eef_quat','gripper_qpos')])
        require(np.isfinite(s).all() and np.isfinite(p).all(), 'nonfinite physics')
        return s, p, contacts(env), bool(done)

    checks, snaps = {}, {}
    for name in ('A_native', *BRANCHES, *CONTROLS):
        with (folder/(name+'.jsonl')).open() as f:
            row, after = (json.loads(x) for x in islice(f,t,t+2))
        require(np.array_equal(row['state'],state), 'unmatched branch')
        s,p,c,done = step(row['action'])
        checks[name] = err(s,p,row['next_state'],after['proprio'])
        require(done == row['success'], 'control termination mismatch')
        if name == 'A_native':
            s0,p0,c0 = s,p,c
        elif name in CONTROLS:
            require(np.array_equal(s,s0) and np.array_equal(p,p0) and c==c0, 'control repeats')
        else:
            a = np.asarray(row['action'])
            j, = np.flatnonzero(a!=commands[0]['action'])
            b = a.copy()
            b[j] = grid.cmd[np.argmin(abs(grid.cmd[:,j]-a[j])),j]
            _,pp,cc,_ = step(b)
            snaps[name] = dict(nearest=b.tolist(), pos=float(np.linalg.norm(pp[:3]-p[:3])),
                               angle=float(quat_angle(pp[3:7],p[3:7])), contact_change=(cc!=c))
    bounds = np.max(list(checks.values()),axis=0)
    result = dict(world=folder.name, tick=t, limits=LIMITS.tolist(), errors=checks,
                  worst=bounds.tolist(), local_ok=bool((bounds<=LIMITS).all()),
                  state_1e10=bool(bounds[0]<=1e-10), nearest_grid=snaps)
    full = {c['id']:step(c['action']) for c in commands}
    require(np.array_equal(full[commands[0]['id']][0],s0), 'nominal mismatch')
    result['reverse_bitwise'] = True
    for cmd in reversed(commands):
        s,p,c,d = full[cmd['id']]
        rs,rp,rc,rd = step(cmd['action'])
        require(np.array_equal(s,rs) and np.array_equal(p,rp) and c==rc and d==rd, 'order effect')
    result['responses'] = {}
    for cmd in commands:
        s,p,c,d = full[cmd['id']]
        _,cp,cc,_ = step(cmd['action'],cold=True)
        result['responses'][cmd['id']] = dict(proprio=p.tolist(),touch=c,done=d,
                                               cold_proprio=cp.tolist(),cold_touch=cc)
    return result


def run(root, design, repo, out, start, stride):
    from libero.libero.envs.env_wrapper import ControlEnv
    import importlib.metadata
    require(Path(sys.modules['libero.libero.envs.env_wrapper'].__file__).resolve().is_relative_to(repo),
            'unexpected LIBERO implementation')
    versions = {k:importlib.metadata.version(k) for k in ('numpy','scipy','mujoco','robosuite')}
    require(versions['mujoco']=='2.3.7' and versions['robosuite']=='1.4.0', 'wrong simulator')
    manifest = (root / 'SHA256SUMS.txt').read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, 'E1 archive')
    hashes = {k:h for h,k in (r.split('  ',1) for r in manifest.decode().splitlines())}
    grid = Grid(json.loads((root/'raw/runs/preflight/environment.json').read_text()))
    groups = defaultdict(list)
    data = (design/'commands.jsonl').read_bytes()
    for line in data.splitlines():
        cmd = json.loads(line)
        groups[cmd['world']].append(cmd)
    require(len(groups)==40 and all(len(v)==56 for v in groups.values()), 'incomplete design')
    out.mkdir(parents=True,exist_ok=True)
    for name in list(groups)[start::stride]:
        folder, = (root/'raw/runs').glob('e1_dev40_*/'+name)
        for path in [folder/'world.json',folder/'initial_state.npy',*folder.glob('*.jsonl')]:
            require(hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.relative_to(root).as_posix()],
                    'E1 source mismatch')
        w = json.loads((folder/'world.json').read_text())
        bddl, = [p for p in (repo/'libero/libero/bddl_files/libero_10').glob('*.bddl')
                 if hashlib.sha256(p.read_bytes()).hexdigest()==w['bddl_sha']]
        seed = w['seed']
        random.seed(seed)
        np.random.seed(seed)
        env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False,
                         has_offscreen_renderer=False, use_camera_obs=False)
        try:
            random.seed(seed)
            np.random.seed(seed)
            env.seed(seed)
            env.reset()
            require(np.array_equal(env.get_sim_state(),np.load(folder/'initial_state.npy')),
                    f'reset {name}')
            res = replay(env,folder,groups[name],grid)
            res.update(versions=versions, design_sha256=hashlib.sha256(data).hexdigest(),
                       task=w['task'], bddl_sha256=w['bddl_sha'], reset_exact=True)
        finally:
            env.close()
        with (out/(name+'.json')).open('x') as f:
            json.dump(res,f,allow_nan=False)
        print(name, res['local_ok'],res['worst'],flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('archive','design','libero','output'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stride',type=int,default=1)
    a = ap.parse_args()
    repo = a.libero.resolve()
    base = repo/'libero/libero'
    sys.path.insert(0,str(repo))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(LIBERO_CONFIG_PATH=tmp,MPLCONFIGDIR=tmp,NUMBA_CACHE_DIR=str(repo/'numba'))
        (Path(tmp)/'config.yaml').write_text(json.dumps(dict(benchmark_root=str(base),
                                   bddl_files=str(base/'bddl_files'),assets=str(base/'assets'))))
        run(a.archive,a.design,repo,a.output,a.start,a.stride)
