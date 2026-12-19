"""Verify the old development logs and prepare a new, unlabelled local design."""
from collections import defaultdict
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from action_grid import Grid, NAMES

MANIFEST = "3e293b82f29289b20a47fac5078517444c9a6e2f6d2af1eb1d99a1468692887a"
BRANCHES = ("X_POS", "X_NEG", "Y_POS", "Y_NEG", "Z_POS", "Z_NEG")
CONTROLS = ("NOOP", "NOOP_REPEAT")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def quat_angle(q, r):
    q, r = np.asarray(q), np.asarray(r)
    q, r = q / np.linalg.norm(q), r / np.linalg.norm(r)
    if q @ r < 0:
        r = -r
    return 4 * np.arctan2(np.linalg.norm(q-r), np.linalg.norm(q+r))


def repeated(actions):
    """One mean response per (command, world), then medians over pairs and commands."""
    rows = []
    for action, appearances in actions.items():
        if len(appearances) < 2:
            continue
        means = [np.mean(vals, axis=0) for vals in appearances.values()]
        distances = [np.linalg.norm(u-v) for u, v in itertools.combinations(means, 2)]
        rows.append(dict(**dict(zip(NAMES,action)), worlds=len(means),
                         rows=sum(map(len, appearances.values())),
                         median_between_worlds=np.median(distances)))
    return rows


def run(root, dest):
    manifest = (root / "SHA256SUMS.txt").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "unknown E1 manifest")
    hashes = {k: h for h, k in (line.split("  ", 1) for line in manifest.decode().splitlines())}
    checked = set()

    def verify(path):
        key = path.relative_to(root).as_posix()
        buf = path.read_bytes()
        require(hashlib.sha256(buf).hexdigest() == hashes[key], key)
        checked.add(key)
        return buf

    raw = root / "raw"
    grid = Grid(json.loads(verify(raw / "runs/preflight/environment.json")))
    freeze = json.loads(verify(raw / "E1_FREEZE.json"))
    for name in ("e1.py", "e0.py", "menu.py"):
        verify(raw / name)
    native_actions = defaultdict(lambda: defaultdict(list))
    all_tokens, native_ids, old, designs, contrasts, local = [], [], [], [], [], []
    for ordinal, w in enumerate(freeze["worlds"]):
        world = w["world"]
        folder, = (raw / "runs").glob("e1_dev40_*/" + world)
        res = json.loads(verify(folder / "RESULTS.json"))
        t = res["trigger_tick"]
        require(res["world"] == world and res["task"] == w["task"] == ordinal % 10, world)
        fetched = {}
        for name in ("A_native", *CONTROLS, *BRANCHES):
            log = [json.loads(line) for line in verify(folder / (name+".jsonl")).splitlines()]
            require(t + 1 < len(log), "missing post-action observation")
            require(all(r["tick"] == k for k,r in enumerate(log)), "tick gap")
            require(all(a["next_state"] == b["state"] for a,b in zip(log,log[1:])), "state gap")
            ids = np.array([r["token_ids"] for r in log])
            raw_a, act = grid.decode(ids)
            require(np.array_equal(raw_a, [r["raw_action"] for r in log]), f"raw {world} {name}")
            mismatch = np.flatnonzero(np.any(act != [r["action"] for r in log], axis=1))
            require(mismatch.tolist() == ([t] if name in BRANCHES else []), "unexpected override")
            all_tokens.append(ids)
            fetched[name] = (log[t], log[t+1], int(log[-1]["success"]))
            if name == "A_native":
                native_ids.append(ids)
                for k in range(len(log)-1):
                    dp = np.subtract(log[k+1]["proprio"][:3], log[k]["proprio"][:3])
                    native_actions[tuple(act[k])][world].append(dp)
        base, next_b, y0 = fetched["A_native"]
        require(y0 == res["y0"], world)
        for name in CONTROLS:
            require(fetched[name][2] == y0, "control outcome")
            for idx in (0,1):
                for key in ("state","proprio","action","next_state","token_ids"):
                    require(fetched[name][idx][key] == (base,next_b)[idx][key], "control mismatch")
        pairs = []
        for branch_id, name in enumerate(BRANCHES):
            r, nx, y = fetched[name]
            for key in ("state","proprio","image_sha","input_ids_sha","pixel_tensor_sha",
                        "token_ids","raw_action"):
                require(r[key] == base[key], f"branch mismatch {key}")
            axis = branch_id // 2
            da = np.subtract(r["action"], base["action"])
            require(np.flatnonzero(da).tolist() == [axis], "wrong intervention axis")
            require(np.isclose(da[axis], (-1)**branch_id*.05, rtol=0., atol=1e-15), "step")
            value = r["action"][axis]
            error = np.abs(grid.cmd[:,axis] - value)
            nearest = int(np.argmin(error))
            p, q = nx["proprio"], next_b["proprio"]
            dpos = np.subtract(p[:3],q[:3])
            pairs.append(dpos)
            old.append(dict(world=world, task=w["task"], tick=t, branch=name, axis=NAMES[axis],
                            nominal=base["action"][axis], overridden=value, nearest=grid.cmd[nearest,axis],
                            abs_error=error[nearest], exact=int(error[nearest]==0),
                            dx=dpos[0], dy=dpos[1], dz=dpos[2], delta_pos=np.linalg.norm(dpos),
                            delta_rot_rad=quat_angle(p[3:7],q[3:7]),
                            delta_fingers_l2=np.linalg.norm(np.subtract(p[7:],q[7:])),
                            y0=y0, y=y, flip=int(y!=y0)))
        # Columns of the symmetric finite difference for next-step EE position only.
        jac = (np.array(pairs)[::2]-np.array(pairs)[1::2]).T/.1
        local.append(dict(world=world, tick=t,
                          **{f"d{NAMES[i]}_d{NAMES[j]}":jac[i,j] for i,j in np.ndindex(3,3)},
                          **{f"s{k+1}":v for k,v in enumerate(np.linalg.svd(jac,compute_uv=False))}))
        cmds, cells = grid.design(world,t,base["token_ids"],ordinal)
        designs.extend(cmds)
        contrasts.extend(cells)

    ids = np.concatenate(all_tokens)
    nid = np.concatenate(native_ids)
    _, executed = grid.decode(ids)
    aliases = {}
    for j, name in enumerate(NAMES):
        by_cmd = defaultdict(set)
        for tok, a in zip(ids[:,j], executed[:,j]):
            by_cmd[float(a)].add(int(tok))
        aliases[name] = {str(k):sorted(v) for k,v in by_cmd.items() if len(v)>1}
    rep = repeated(native_actions)
    summary = dict(manifest_sha256=MANIFEST, checked_inputs=len(checked), worlds=len(freeze["worlds"]),
                   trajectories=len(all_tokens), decoded_rows=len(ids), raw_exact=len(ids),
                   unchanged_commands=len(ids)-len(old), overrides=len(old), native_calls=len(nid),
                   native_distinct_sequences=len(np.unique(nid, axis=0)),
                   native_distinct_commands=len(np.unique(grid.decode(nid)[1],axis=0)),
                   native_adjacent=sum(len(a)-1 for a in native_ids),
                   distinct_tokens=[len(np.unique(c)) for c in ids.T],
                   distinct_commands=[len(np.unique(c)) for c in executed.T], observed_aliases=aliases,
                   repeated_commands=len(rep), repeated_rows=sum(r["rows"] for r in rep),
                   median_between_worlds=np.median([r["median_between_worlds"] for r in rep]),
                   exact_overrides=sum(r["exact"] for r in old), flips=sum(r["flip"] for r in old),
                   worlds_with_flip=len({r["world"] for r in old if r["flip"]}),
                   center_singular_medians=[np.median([r[f"s{k}"] for r in local]) for k in [1,2,3]],
                   by_axis={}, proposed_commands=len(designs), proposed_tables=len(contrasts))
    for name in NAMES[:3]:
        data = [r for r in old if r["axis"] == name]
        summary["by_axis"][name] = dict(n=len(data), flips=sum(r["flip"] for r in data),
            **{k:dict(zip(("min","median","max"),np.quantile([r[k] for r in data],[0,.5,1])))
               for k in ("abs_error","delta_pos","delta_rot_rad","delta_fingers_l2")})
    require((len(ids),len(old),len(all_tokens)) == (134570,240,360), "incomplete DEV split")
    dest.mkdir(parents=True,exist_ok=False)
    for file, rows in (("paired.csv",old),("repeated.csv",rep),("position_jacobian.csv",local),
                       ("tables.csv",contrasts)):
        write_csv(dest/file, rows)
    with (dest/"commands.jsonl").open("x") as stream:
        for command in designs:
            stream.write(json.dumps(command,allow_nan=False)+"\n")
    report = json.dumps(summary, indent=2,allow_nan=False)
    (dest/"summary.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path, help="work/e1 with SHA256SUMS.txt and raw/")
    ap.add_argument("output", type=Path, help="new output directory")
    args = ap.parse_args()
    run(args.archive, args.output)
