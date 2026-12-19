"""Exploratory follow-up. Fixed post-trigger commands, never closed-loop."""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from itertools import islice, product
import numpy as np
from action_grid import Grid
from audit import require, write_csv, MANIFEST


def observe(env):
    """Evaluate contacts from an independent MuJoCo data copy at the final qpos."""
    import mujoco
    m = env.sim.model
    d = copy.copy(env.sim.data._data)
    mujoco.mj_forward(m._model, d)
    finger_ids = {m.geom_name2id(g) for g in env.robots[0].gripper.important_geoms['left_finger']}
    mug = m.body_name2id("porcelain_mug_1_main")
    force = np.zeros(6)
    normal = 0.
    penetration = 0.
    touched = False
    for idx,c in enumerate(d.contact[:d.ncon]):
        if c.dist > 0:
            continue
        if any(i in finger_ids and m.geom_bodyid[j]==mug
               for i,j in [(c.geom1,c.geom2),(c.geom2,c.geom1)]):
            touched = True
            penetration = max(penetration,-c.dist)
            mujoco.mj_contactForce(m._model,d,idx,force)
            normal += force[0]
    return int(touched), normal, penetration


def study(folder, repo, grid, ref, full):
    from libero.libero.envs.env_wrapper import ControlEnv
    meta = json.loads((folder/'world.json').read_text())
    bddl, = [p for p in (repo/'libero/libero/bddl_files/libero_10').glob('*.bddl')
             if hashlib.sha256(p.read_bytes()).hexdigest()==meta['bddl_sha']]
    t = ref['tick']
    with (folder/'A_native.jsonl').open() as f:
        log = [json.loads(line) for line in islice(f,t+5)]
    require(len(log)==t+5 and meta['task']==6,'wrong world or short prefix')
    seed = meta['seed']
    random.seed(seed)
    np.random.seed(seed)
    env = ControlEnv(bddl_file_name=str(bddl),has_renderer=False,has_offscreen_renderer=False,
                     use_camera_obs=False)
    rows = []
    try:
        random.seed(seed)
        np.random.seed(seed)
        env.seed(seed)
        env.reset()
        require(np.array_equal(env.get_sim_state(),np.load(folder/'initial_state.npy')),'reset')
        require(env.env.control_freq==20, 'unexpected control frequency')
        for _ in range(10):
            env.step([0,0,0,0,0,0,-1])
        for r in log[:t]:
            env.set_state(np.array(r['state']))
            env.step(r['action'])
        robot = env.robots[0]
        aux = {k:getattr(env.sim.data,k).copy() for k in
               ('ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')}
        gripper, goal = robot.gripper.current_action.copy(),robot.controller.goal_ori.copy()
        clock = {k:getattr(env.env,k) for k in ('timestep','cur_time','done')}
        levels = range(13) if full else [0,8]
        for u,v in product(levels,repeat=2):
            env.set_state(np.array(log[t]['state']))
            for k,val in aux.items():
                getattr(env.sim.data,k)[:] = val
            robot.gripper.current_action = gripper.copy()
            robot.controller.goal_ori = goal.copy()
            for k,val in clock.items():
                setattr(env.env,k,val)
            tok = np.array(log[t]['token_ids'])
            idx = grid.indices(tok)
            desired = idx[3:5]+[-u,v]
            require(np.all((0<=desired)&(desired<grid.n-1)), 'boundary')
            tok[3:5] = grid.vocab - 1 - desired
            _,a = grid.decode(tok)
            for step in range(1,6):
                obs,_,done,_ = env.step(a.tolist() if step==1 else log[t+step-1]['action'])
                require(not done,'unexpected termination')
                hit,force,depth = observe(env)
                if full and step==1 and u in [0,8] and v in [0,8]:
                    key = folder.name+'/'+{(0,0):'00',(0,8):'33',(8,0):'32',(8,8):'50'}[u,v]
                    prior = ref['responses'][key]
                    p = np.concatenate([obs['robot0_'+k] for k in ('eef_pos','eef_quat','gripper_qpos')])
                    require(np.array_equal(p,prior['proprio']) and
                            bool(hit)==('left_finger/porcelain_mug_1_main' in prior['touch']),
                            'cannot reproduce selected case')
                rows.append(dict(world=folder.name, tick=t, rx_bins=-u, ry_bins=v,
                                 rx=a[3], ry=a[4], ms=50*step, left_mug=hit,
                                 normal_sum_N=force, max_penetration_m=depth))
    finally:
        env.close()
    return rows


def run(root, repo, physics, output):
    manifest = (root/'SHA256SUMS.txt').read_bytes()
    require(hashlib.sha256(manifest).hexdigest()==MANIFEST,'archive')
    hashes = {k:h for h,k in (r.split('  ',1) for r in manifest.decode().splitlines())}
    grid = Grid(json.loads((root/'raw/runs/preflight/environment.json').read_text()))
    out = []
    for folder in sorted((root/'raw/runs').glob('e1_dev40_*/*_t06')):
        for name in ['A_native.jsonl','world.json','initial_state.npy']:
            file = folder/name
            require(hashlib.sha256(file.read_bytes()).hexdigest()==hashes[file.relative_to(root).as_posix()],
                    'input integrity')
        ref = json.loads((physics/(folder.name+'.json')).read_text())
        require(ref['local_ok'] and ref['world']==folder.name,'bad replay')
        out.extend(study(folder,repo,grid,ref,folder.name.endswith('_26_t06')))
    require(len(out)==905, 'incomplete sweep')
    write_csv(output,out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('root','repo','physics','output'):
        ap.add_argument(name,type=Path)
    a = ap.parse_args()
    repo=a.repo.resolve()
    base=repo/'libero/libero'
    sys.path.insert(0,str(repo))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(LIBERO_CONFIG_PATH=tmp,MPLCONFIGDIR=tmp,NUMBA_CACHE_DIR=str(repo/'numba'))
        (Path(tmp)/'config.yaml').write_text(json.dumps(dict(benchmark_root=str(base),
                                   bddl_files=str(base/'bddl_files'),assets=str(base/'assets'))))
        run(a.root,repo,a.physics,a.output)
