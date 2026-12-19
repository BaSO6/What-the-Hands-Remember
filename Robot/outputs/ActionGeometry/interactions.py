"""Summarize the local one-step 2x2 contrasts. All grouping is descriptive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from audit import write_csv, require
from action_grid import NAMES, SCALES

CELLS = ("c00", "c01", "c10", "c11")
SIGN = np.array([1., -1., -1., 1.])
TYPES = dict(zip(NAMES, "TTTRRRG"))
PAIRS = ("TT","TR","TG","RR","RG")


def local_vectors(rows, prefix=""):
    p = np.array([r[prefix+"proprio"] for r in rows])
    pos = p[:, :3] - p[0, :3]
    rot = Rotation.from_quat(p[:, 3:7])
    theta = (rot[0].inv()*rot).as_rotvec()
    fingers = p[:, 7:9] - p[0, 7:9]
    return pos, theta, fingers


def contrast(table, response, commands, control):
    refs = [table[key] for key in CELLS]
    sample = [commands[k] for k in refs]
    a = np.array([c['action'] for c in sample])
    require(all(c['world']==table['world'] and c['tick']==int(table['tick']) for c in sample),
            'crossed worlds')
    i,j = NAMES.index(table['i']),NAMES.index(table['j'])
    require(np.flatnonzero(a[1]!=a[0]).tolist()==[j] and
            np.flatnonzero(a[2]!=a[0]).tolist()==[i] and
            np.allclose(SIGN@a,0,atol=1e-15,rtol=0), 'not a matched command rectangle')
    rows = [response[k] for k in refs]
    y = local_vectors(rows)
    cold = local_vectors(rows,"cold_")
    out = {**table, "group": TYPES[table["i"]]+TYPES[table["j"]],
           "di":a[2,i]-a[0,i],"dj":a[1,j]-a[0,j]}
    for k,unit in enumerate(("pos","rot","finger")):
        mixed = SIGN @ y[k]
        norm = np.linalg.norm(mixed)
        denom = np.linalg.norm(y[k][1])+np.linalg.norm(y[k][2])
        out[unit] = norm
        out[unit+"_sum_main"] = denom
        out[unit+"_ratio"] = (norm/denom if denom > 1e-14 else None)
        out[unit+"_cold_diff"] = np.linalg.norm(mixed - SIGN @ cold[k])
        out[unit+"_above_4err"] = int(norm > 4*control['worst'][k+1])
        for t,v in enumerate(mixed):
            out[f'{unit}_{t}'] = v
    out['touch_bits'] = ''.join(str(int(bool(r['touch']))) for r in rows)
    out['touch_mix'] = int(SIGN @ [bool(r['touch']) for r in rows])
    out['cold_touch_mix'] = int(SIGN @ [bool(r['cold_touch']) for r in rows])
    out['state_1e10'] = int(control['state_1e10'])
    out['local_ok'] = int(control['local_ok'])
    return out


def describe(records):
    x = dict(n=len(records), worlds=len({r["world"] for r in records}),
             touch_mixed=sum(r["touch_mix"]!=0 for r in records))
    for key in ("pos","rot","finger"):
        values = [r[key] for r in records]
        x[key+"_median"], x[key+"_p90"],x[key+"_max"] = np.quantile(values,[.5,.9,1])
        x[key+"_above_4err"] = sum(r[key+"_above_4err"] for r in records)
        x[key+"_cold_max"] = max(r[key+"_cold_diff"] for r in records)
        ratios = [r[key+"_ratio"] for r in records if r[key+"_ratio"] is not None]
        x[key+"_ratio_median"] = np.median(ratios) if ratios else None
    return x


def run(design, physics, out):
    buf = (design/'commands.jsonl').read_bytes()
    sha = hashlib.sha256(buf).hexdigest()
    commands = {r['id']:r for r in map(json.loads,buf.splitlines())}
    controls = {}
    response = {}
    for p in sorted(physics.glob('*.json')):
        res = json.loads(p.read_text())
        require(p.stem==res['world'] and res['design_sha256']==sha and
                res['reset_exact'] and res['reverse_bitwise'], 'replay source mismatch')
        controls[p.stem] = res
        require(set(res['responses'])=={k for k,v in commands.items() if v['world']==p.stem},
                "missing response")
        response.update(res['responses'])
    require(len(controls)==40 and len(response)==len(commands)==2240,'incomplete pilot')
    with (design/'tables.csv').open() as f:
        rows = [contrast(t,response,commands,controls[t['world']]) for t in csv.DictReader(f)]
    require(len(rows)==1680, 'incomplete contrasts')
    clean = [r for r in rows if r['local_ok']]
    good = [r for r in clean if r['state_1e10']]
    groups, pairs = [], []
    for n in SCALES:
        for subset, states in [('local',clean),('strict_state',good)]:
            rs = [r for r in states if int(r['bins'])==n]
            for g in PAIRS:
                matched = [r for r in rs if r['group']==g]
                if matched:
                    groups.append(dict(bins=n,subset=subset,group=g,**describe(matched)))
            for i, k in enumerate(NAMES):
                for j in NAMES[i+1:]:
                    matches = [r for r in rs if (r["i"],r["j"])==(k,j)]
                    if matches:
                        pairs.append(dict(bins=n,subset=subset,i=k,j=j,**describe(matches)))
    checks = [dict(world=w, task=r['task'],tick=r['tick'],local_ok=int(r['local_ok']),
                   state_1e10=int(r['state_1e10']), **dict(zip(
                   ['max_state_inf','max_pos_m','max_rot_rad','max_fingers_m'],r['worst'])))
              for w,r in controls.items()]
    nearest = [v for r in controls.values() for v in r['nearest_grid'].values()]
    summ = dict(worlds=len(checks),local_pass=sum(r['local_ok'] for r in checks),
                state_at_most_1e_10=sum(r['state_1e10'] for r in checks),
                worst=np.max([r['worst'] for r in controls.values()],axis=0).tolist(),
                paired_controls=sum(len(r['errors']) for r in controls.values()),
                responses=len(response), reverse_equal=sum(r['reverse_bitwise'] for r in controls.values()),
                active_finger_contact=sum(bool(r['touch']) for r in response.values()),
                cold_contact_mismatch=sum(r['touch']!=r['cold_touch'] for r in response.values()),
                nominal_with_contact=sum(bool(v['touch']) for k,v in response.items() if k.endswith('/00')),
                local_tables=len(clean), local_nonzero_touch=sum(r['touch_mix']!=0 for r in clean),
                local_touch_worlds=sorted({r['world'] for r in clean if r['touch_mix']!=0}),
                cold_touch_mix_mismatch=sum(r['cold_touch_mix']!=r['touch_mix'] for r in clean),
                nearest_snap_contact_set_change=sum(r['contact_change'] for r in nearest),
                nearest_snap_distance_m=np.quantile([r['pos'] for r in nearest],[0,.5,1]).tolist(),
                local=describe(clean),strict_state=describe(good) if good else None)
    out.mkdir(parents=True,exist_ok=False)
    for name, seq in [('controls',checks), ('interactions',rows), ('by_group',groups), ('by_pair',pairs)]:
        write_csv(out/(name+'.csv'),seq)
    (out/'summary.json').write_text(json.dumps(summ,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summ,indent=2,allow_nan=False))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('design','physics','out'):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    run(args.design,args.physics,args.out)
