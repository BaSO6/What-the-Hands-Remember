"""Reconstruct 1/2/3-step teacher kernels from existing real DEV rollouts.

No new simulator steps or GPU calls. These are privileged archival response
diagnostics, not an execution-time observable student or independent test set.
"""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
F = OUT.parent / "gct_feedback_identification_20261118"
sys.path.insert(0, str(F))
from evaluate_response import records, fit_predict


def read(p):
    with gzip.open(p, "rt") as stream:
        return json.load(stream)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def signature(branch):
    # Runtime, cache tokens and feedback-window metadata are intentionally not
    # dynamics. Retain actual commands, pre/post physical observations,
    # contacts, rewards and termination in this strict comparison.
    keys = ("step", "sent", "pre", "post", "contact_count", "min_contact_distance", "done", "reward")
    rows = [{k: r[k] for k in keys} for r in branch["rows"]]
    return dict(witness=branch["witness"], success=branch["success"], rows=rows)


def main():
    original = records(F / "short_fixed12/RESULTS.json", F / "virtual_response_probe")
    data, response_rows, controls, manifest = [], [], [], []
    terminal = {
        h: {w["episode"]: w for w in json.loads((F / f"terminal_fixed{h}/RESULTS.json").read_text())["worlds"]}
        for h in (3, 6, 12)
    }
    for row in original:
        ep, arm = row["ep"], row["arm"]
        probes = json.loads((F / "virtual_response_probe" / (ep + ".json")).read_text())
        no = read(F / "terminal_fixed6" / ep / "noop_closed.json.gz")
        branch = read(F / "terminal_fixed6" / ep / (arm + "_closed.json.gz"))
        pulse = np.asarray(branch["rows"][0]["sent"]) - no["rows"][0]["sent"]
        assert np.array_equal(pulse, np.asarray(probes["arms"][arm]["first_action"]) - probes["arms"]["noop"]["first_action"])
        delta, dt = [], []
        for k in (1, 2, 3):
            delta.append(np.asarray(branch["rows"][k]["sent"]) - no["rows"][k]["sent"])
            dt.append(no["rows"][k]["pre"]["time"] - no["rows"][k - 1]["pre"]["time"])
        assert np.allclose(dt, .05, atol=1e-9, rtol=0)
        delta = np.stack(delta)
        assert np.array_equal(delta[0], probes["arms"][arm]["response"]["delta_next_a"])
        axis = np.asarray(probes["direction"])
        kernels = dict(teacher_r1=delta[0], teacher_j2=np.sum(delta[:2] * np.asarray(dt[:2])[:, None], axis=0),
                       teacher_j3=np.sum(delta * np.asarray(dt)[:, None], axis=0), teacher_r3=delta[2])
        current = dict(row)
        for key, response in kernels.items():
            n = np.linalg.norm(pulse[:3])
            gain = float(-response[:3] @ pulse[:3] / n ** 2) if n > 1e-10 else 0.
            align = float(unit(response[:3]) @ unit(pulse[:3])) if n > 1e-10 else 0.
            extra = np.r_[response, response[:3] @ axis, gain, align]
            current[key] = np.r_[row["state_plus_physical"], extra]
        assert np.allclose(current["teacher_r1"], row["state_plus_response"], atol=1e-12, rtol=0)
        data.append(current)
        term = {}
        for h in (3, 6, 12):
            rr = next(r for r in terminal[h][ep]["rows"] if r["arm"] == arm)
            term[str(h)] = rr["terminal_interaction"]
        response_rows.append(dict(world_id=ep, task=row["task"], arm=arm,
                                  instantaneous_response=json.dumps(delta.tolist()),
                                  integral_j3=json.dumps(kernels["teacher_j3"].tolist()),
                                  first_response_zero=bool(np.linalg.norm(delta[0]) <= 1e-9),
                                  delayed_response=bool(np.linalg.norm(delta[0]) <= 1e-9 and np.linalg.norm(delta[1:]) > 1e-9),
                                  terminal_interaction_by_window=json.dumps(term),
                                  terminal_any_nonzero=any(v != 0 for v in term.values())))
    # Include every archived arm, even zero gripper edits, in control auditing.
    for ep in sorted({r["ep"] for r in original}):
        for arm in ("noop", "geometry", "random_matched", "grip_gate"):
            branches = {}
            for h in (3, 6, 12):
                path = F / f"terminal_fixed{h}" / ep / (arm + "_closed.json.gz")
                branches[h] = read(path)
                manifest.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            controls.append(dict(world_id=ep, arm=arm,
                                 exact_closed_dynamics_across_windows=signature(branches[3]) == signature(branches[6]) == signature(branches[12])))
    assert all(r["exact_closed_dynamics_across_windows"] for r in controls), "Closed-loop control changed across delay conditions"
    variants = ("state_only", "state_plus_physical", "teacher_r1", "teacher_j2", "teacher_j3", "teacher_r3")
    output = []
    for task in sorted({r["task"] for r in data}):
        train = [r for r in data if r["task"] != task]
        test = [r for r in data if r["task"] == task]
        predictions = {key: fit_predict(train, test, key)[0] for key in variants}
        counts = Counter(r["ep"] for r in train)
        train_y = np.array([r["y"] for r in train])
        w = np.array([1 / counts[r["ep"]] for r in train])
        order = np.argsort(train_y)
        median = float(train_y[order][np.searchsorted(np.cumsum(w[order]), .5 * w.sum())])
        for i, r in enumerate(test):
            output.append(dict(world_id=r["ep"], task=task, arm=r["arm"], true_mm=r["y"],
                               zero=0., training_median=median, **{k:float(v[i]) for k,v in predictions.items()}))
    def metric(rr, key):
        return float(np.mean([abs(r[key] - r["true_mm"]) for r in rr]))
    keys = ("zero", "training_median") + variants
    report = dict(scope="Exploratory old32 DEV LOTO. Multi-step teacher reconstructed from archived closed-loop commands; independent re-probe verifies R1 only.",
                  worlds=32, candidates=len(data), closed_control_comparisons=len(controls),
                  exact_closed_controls=sum(r["exact_closed_dynamics_across_windows"] for r in controls),
                  mae_mm={k:metric(output,k) for k in keys},
                  by_task={t:{k:metric([r for r in output if r["task"]==t],k) for k in keys}
                           for t in sorted({r["task"] for r in output})},
                  first_response_zero=sum(r["first_response_zero"] for r in response_rows),
                  delayed_response=sum(r["delayed_response"] for r in response_rows),
                  delayed_terminal_interaction=sum(r["delayed_response"] and r["terminal_any_nonzero"] for r in response_rows),
                  capacity="Unchanged original Ridge: 8 effective slopes plus intercept per model, training tasks only.",
                  kernel_units="J_H=sum dt*delta_action, action-seconds. All recorded dt=0.05 s.",
                  causal_scope="Feedback is restored after each delay window. Terminal contrasts compare feedback schedules, and do not identify a natural indirect effect.",
                  limitations=["No deployment student validated", "Archived H2/H3 have no independent fresh camera/probe verification", "Old32 DEV informed the hypothesis; confirmation reserved for new DEV32", "OOF improvements do not imply closed-loop net rescue"])
    def dump(name, rows):
        with (OUT/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump("archival_multistep_response.csv",response_rows)
    dump("archival_multistep_oof.csv",output)
    dump("archival_window_closed_control.csv",controls)
    (OUT/"ARCHIVAL_MULTISTEP_RESPONSE.json").write_text(json.dumps(report,indent=2)+"\n")
    (OUT/"ARCHIVAL_WINDOW_SOURCE_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
