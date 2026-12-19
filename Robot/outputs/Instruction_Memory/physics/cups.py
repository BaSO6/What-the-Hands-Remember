"""Physical tail of the two-cup task. No language, target labels or policy are used here."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
try:
    import mujoco as mj
except ImportError:
    mj = None  # Rechecking saved traces only needs NumPy.


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
RELATIVE = 'libero/libero/assets/turbosquid_objects/porcelain_mug/porcelain_mug.xml'
ASSET = ROOT / 'work/action_sim' / RELATIVE
COMMIT = '8f1084e3132a39270c3a13ebe37270a43ece2a01'
SOURCE_SHA = 'cd72828fc40d20ccd8d3fb08ae37fbc87cb9957309eb4e3d04244554491f753e'
STATE = mj.mjtState.mjSTATE_INTEGRATION if mj else None
SEED = 801427
N = 12
DT = 0.001
XS = {'L': -0.115, 'R': 0.115}
SCENE_SETTLE = 300
TRIAL = 2100
HOLD = 300
MASS = 0.175


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(torsion=True, asset=ASSET):
    source = asset.read_bytes()
    if sha(source) != SOURCE_SHA:
        raise ValueError('Unexpected LIBERO asset SHA-256')
    # The native segmented collision shell, base and handle, with the visual-only
    # mesh excluded. Scale density uniformly to choose a 175 g empty mug.
    boxes = ET.fromstring(source).findall(".//body[@name='object']/geom[@group='0']")
    if not boxes or any(g.get('type') != 'box' for g in boxes):
        raise ValueError('Missing mug collision boxes')
    volume = sum(8 * np.prod(np.fromstring(g.get('size'), sep=' ')) for g in boxes)
    for g in boxes:
        g.set('density', str(MASS / volume))
        # Only the pad contacts activate twist resistance (condim=4).
        # Use millimetre-scale effective torsional radii at the grip.
        g.set('friction', '0.95 0.004 0.0001')
        g.set('rgba', '0.85 0.86 0.81 1')
    shell = ''.join(ET.tostring(g, encoding='unicode') for g in boxes)
    cups = ''.join(f'<body name="mug{a}"><freejoint name="cup{a}"/>{shell}</body>'
                   for a in XS)
    # A fixed-orientation two-axis gantry and independent opposed sliding fingers.
    # All four degrees of freedom are actuated, with finite forces.
    xml = f"""<mujoco model="two mugs">
      <compiler angle="radian"/>
      <option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic" impratio="10"
              integrator="implicitfast" iterations="60" tolerance="1e-10"/>
      <worldbody>
        <geom name="table" type="box" pos="0 0 -0.025" size="0.35 0.25 0.025"
              rgba="0.5 0.42 0.33 1" friction="0.9 0.005 0.0001"/>
        {cups}
        <body name="carriage" pos="0 0 0.19">
          <joint name="travel" type="slide" axis="1 0 0" damping="82"/>
          <joint name="vertical" type="slide" axis="0 0 1" damping="82"/>
          <geom name="palm" type="box" pos="0 0 0.075" size="0.03 0.09 0.012" mass="0.35"/>
          <body name="front" pos="0 -0.0725 0">
            <joint name="close_front" type="slide" axis="0 1 0" damping="20"/>
            <geom name="pad_front" type="box" pos="0 0 0.012" size="0.027 0.0075 0.052"
                  mass="0.07" condim="4" friction="1 0.005 0.0001" solref="0.004 1"/>
          </body>
          <body name="back" pos="0 0.0725 0">
            <joint name="close_back" type="slide" axis="0 -1 0" damping="20"/>
            <geom name="pad_back" type="box" pos="0 0 0.012" size="0.027 0.0075 0.052"
                  mass="0.07" condim="4" friction="1 0.005 0.0001" solref="0.004 1"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position joint="travel" kp="4200" forcelimited="true" forcerange="-60 60"/>
        <position joint="vertical" kp="4200" forcelimited="true" forcerange="-60 60"/>
        <position joint="close_front" kp="1600" forcelimited="true" forcerange="-20 20"/>
        <position joint="close_back" kp="1600" forcelimited="true" forcerange="-20 20"/>
      </actuator>
    </mujoco>"""
    if not torsion:
        xml = xml.replace('condim="4"', 'condim="3"')
    model = mj.MjModel.from_xml_string(xml)
    return model, len(boxes), sha(xml.encode())


def snapshot(m, d):
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, state, STATE)
    return state


def start(m, rng):
    # Initial placement is done only before settling. The shell center in the
    # LIBERO object's local frame is approximately (15 mm, -1.6 mm).
    d = mj.MjData(m)
    for name, x in XS.items():
        dx, dy = rng.uniform(-.003, .003, 2)
        yaw = rng.uniform(-.08, .08)
        cs, sn = np.cos(yaw), np.sin(yaw)
        center = np.array([x+dx, dy]) - np.array([[cs, -sn], [sn, cs]]) @ [.015, -.0016]
        d.joint('cup'+name).qpos[:] = [*center, .003, np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
    mj.mj_step(m, d, nstep=SCENE_SETTLE)
    if d.warning.number.any() or np.max(np.abs(d.qvel)) > .01:
        raise RuntimeError('Initial state did not settle')
    return snapshot(m, d)


def plan(action, close):
    t = np.arange(TRIAL) * DT
    def ramp(t0, duration):
        r = np.clip((t - t0)/duration, 0, 1)
        return r*r*(3 - 2*r)
    x = XS[action]*ramp(0, .4)
    z = -.117*ramp(.45, .4) + .125*ramp(1.25, .45)
    squeeze = (.028 if close else 0.) * ramp(.90, .25)
    return np.column_stack((x, z, squeeze, squeeze))


def simulate(m, state, controls):
    d = mj.MjData(m)
    mj.mj_setState(m, d, state, STATE)
    np.testing.assert_array_equal(state, snapshot(m, d))
    cup = [m.body('mug'+a).id for a in XS]
    carriage, front, back = [m.body(n).id for n in ('carriage', 'front', 'back')]
    # Map the cup-pad contacts, regardless of the geom order in each contact.
    pads = [m.geom('pad_'+name).id for name in ('front','back')]
    lookup = np.full((m.ngeom, m.ngeom), -1, dtype=int)
    for i, c in enumerate(cup):
        for j, pad in enumerate(pads):
            lookup[m.geom_bodyid == c, pad] = lookup[pad, m.geom_bodyid == c] = 2*i+j
    force = np.empty(6)
    trace = np.empty((len(controls), 16))
    for step, u in enumerate(controls):
        d.ctrl[:] = u
        mj.mj_step(m, d)
        # mj_step leaves xpos, xquat and constraint forces at the same
        # pre-integration configuration. Store them together.
        trace[step, :6] = d.xpos[cup].ravel()
        trace[step, 6:8] = d.xmat[cup, 8]
        trace[step, 8:12] = 0.
        contacts = d.contact
        mapping = lookup[contacts.geom1, contacts.geom2]
        for ci in np.flatnonzero(mapping >= 0):
            mj.mj_contactForce(m, d, int(ci), force)
            trace[step, 8+mapping[ci]] += force[0]
        trace[step, 12:15] = d.xpos[carriage]
        trace[step, 15] = d.xpos[back, 1] - d.xpos[front, 1] - .015
    if d.warning.number.any() or not np.isfinite(trace).all():
        raise RuntimeError('Simulation error')
    return trace


def endpoints(tr):
    # No target or action argument. Evaluate both cups on the same trace.
    p = tr[:, :6].reshape(-1, 2, 3)
    change = 1000 * (p - p[0])
    maximum = np.linalg.norm(change, axis=2).max(axis=0)
    tilt = np.degrees(np.arccos(np.clip(tr[:, 6:8], -1, 1)))
    f = tr[:, 8:12].reshape(-1, 2, 2)
    hold = change[-HOLD:, :, 2]
    paired = f.min(axis=2) >= .2
    out = {}
    for i, name in enumerate(['left', 'right']):
        j = 1-i
        ok = (hold[:, i].min() >= 60 and np.ptp(hold[:, i]) <= 3
              and tilt[-HOLD:, i].max() < 15 and paired[-HOLD:, i].all()
              and maximum[j] <= 2 and tilt[:, j].max() < 2 and f[:, j].max() < .2)
        out[name+'_success'] = int(ok)
        out[name+'_hold_min_mm'] = hold[:, i].min()
        out[name+'_hold_span_mm'] = np.ptp(hold[:, i])
        out[name+'_max_displacement_mm'] = maximum[i]
        out[name+'_max_tilt_deg'] = tilt[:, i].max()
        out[name+'_bilateral_steps'] = int(paired[:, i].sum())
        out[name+'_hold_min_pad_N'] = f[-HOLD:, i].min()
        out[name+'_max_pad_N'] = f[:, i].max()
    return out


def write_csv(path, rows):
    keys = ['scene','action','left_success','right_success']
    keys.extend(k for k in rows[0] if k not in keys)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


FILES = [('branches', 'traces'), ('open_gripper', 'open_gripper_traces'),
         ('no_torsion', 'no_torsion_traces')]


def verify(directory):
    states = np.load(directory/'initial_states.npy', allow_pickle=False)
    if len(states) != N or len({sha(s.tobytes()) for s in states}) != N:
        raise ValueError('Missing or repeated states')
    expected = {f'{i}_{a}' for i in range(N) for a in XS}
    for table, archive in FILES:
        with (directory/(table+'.csv')).open(encoding='utf-8') as f:
            records = list(csv.DictReader(f))
        keys = [row['scene']+'_'+row['action'] for row in records]
        success = 0
        with np.load(directory/(archive+'.npz'), allow_pickle=False) as data:
            if set(data.files) != expected or set(keys) != expected or len(keys) != len(expected):
                raise ValueError(f'Invalid scene/action keys in {table}')
            for k, row in zip(keys, records):
                trace = data[k]
                u = plan(row['action'], table != 'open_gripper')
                if trace.shape != (TRIAL, 16) or not np.isfinite(trace).all():
                    raise ValueError(f'Invalid trace in {table} {k}')
                for col, arr in [('initial', states[int(row['scene'])]), ('controls', u),
                                 ('trace', trace)]:
                    if sha(arr.tobytes()) != row[col+'_sha256']:
                        raise ValueError(f'{col} hash mismatch in {table} {k}')
                for col, val in endpoints(trace).items():
                    np.testing.assert_allclose(float(row[col]), val, rtol=1e-9, atol=1e-10)
                success += int(row['left_success' if row['action']=='L' else 'right_success'])
        print(f'{table} verified, selected cup successes {success}/{len(records)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, default=ASSET)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--verify', action='store_true', help='Read existing outputs only')
    args = parser.parse_args()
    dest = args.out
    if args.verify:
        return verify(dest)
    if mj is None:
        parser.error('Simulation requires mujoco==2.3.7')
    m, boxes, xmlsha = build(asset=args.asset)
    no_twist, _, no_twist_sha = build(torsion=False, asset=args.asset)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    states = np.stack([start(m, rng) for _ in range(N)])
    np.save(dest/'initial_states.npy', states, allow_pickle=False)
    states = np.load(dest/'initial_states.npy', allow_pickle=False)
    rows, negative, sensitivity = [], [], []
    observed, opened, point = {}, {}, {}
    for scene, s in enumerate(states):
        for action in XS:
            for model, close, target, traces in ((m, True, rows, observed),
                    (m, False, negative, opened), (no_twist, True, sensitivity, point)):
                u = plan(action, close)
                trace = simulate(model, s, u)
                row = dict(scene=scene, action=action, initial_sha256=sha(s.tobytes()),
                           controls_sha256=sha(u.tobytes()), trace_sha256=sha(trace.tobytes()),
                           **endpoints(trace))
                target.append(row)
                traces[f'{scene}_{action}'] = trace
        for action in reversed(XS):
            np.testing.assert_array_equal(simulate(m, s, plan(action, True)),
                                          observed[f'{scene}_{action}'])
    for (table, archive), data, traces in zip(FILES, [rows, negative, sensitivity],
                                              [observed, opened, point]):
        write_csv(dest/(table+'.csv'), data)
        np.savez_compressed(dest/(archive+'.npz'), **traces)
    metadata = dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mj.__version__,
                    source=RELATIVE, libero_commit=COMMIT, asset_sha256=SOURCE_SHA,
                    derived_mjcf_sha256=xmlsha, boxes_per_mug=boxes, mass_kg=m.body('mugL').mass[0],
                    no_torsion_mjcf_sha256=no_twist_sha,
                    scene_seed=SEED, scenes=N, dt_s=DT, settle_steps=SCENE_SETTLE, steps=TRIAL,
                    hold_steps=HOLD, opposite_order_exact_trace_matches=len(observed),
                    selected_cup_success=sum(r['left_success' if r['action']=='L' else 'right_success']
                                              for r in rows),
                    open_control_success=sum(r['left_success']+r['right_success'] for r in negative),
                    no_torsion_selected_success=sum(r['left_success' if r['action']=='L'
                                                    else 'right_success'] for r in sensitivity),
                    open_control_max_displacement_mm=max(r[a+'_max_displacement_mm']
                        for r in negative for a in ('left','right')),
                    trace_columns=['left_x','left_y','left_z','right_x','right_y','right_z',
                                   'left_upright_cos','right_upright_cos',
                                   'left_front_N','left_back_N','right_front_N','right_back_N',
                                   'carriage_x','carriage_y','carriage_z','gap_m'])
    (dest/'summary.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    verify(dest)


if __name__ == '__main__':
    main()
