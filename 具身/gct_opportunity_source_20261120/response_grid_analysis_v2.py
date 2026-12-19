"""CPU-only, task-held-out diagnostics for the preregistered new DEV grid.

The simulator teacher is kept separate from the pre-observable response student.
Labels, zero pulses, early terminals and unsuccessful worlds are all retained.
This script does not run robots, simulations, or frozen-world evaluation.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.decomposition import PCA

OUT = Path(__file__).resolve().parent
F = OUT.parent / "gct_feedback_identification_20261118"
sys.path.insert(0, str(F))
from observable_response_student import context
from new_dev_sources import baseline_path

ARMS = ("toward", "away", "tangent_pos", "tangent_neg", "random0", "random1")
METHODS = ("observable_value", "physical_teacher_value", "teacher_r1",
           "teacher_j3", "student_r1", "student_j3", "student_even_r1", "student_even_j3")


def read(p):
    with gzip.open(p, "rt") as stream:
        return json.load(stream)


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def weights(rows):
    counts = Counter(r["world_id"] for r in rows)
    w = np.array([1 / counts[r["world_id"]] for r in rows])
    return w * len(w) / w.sum()


def ridge(train_x, train_y, test_x, w, intercept=True, slopes=8.):
    """Same value-model effective degrees of freedom in every comparison."""
    mu = np.average(train_x, axis=0, weights=w) if intercept else np.zeros(train_x.shape[1])
    scale = np.sqrt(np.average((train_x - mu) ** 2, axis=0, weights=w))
    scale[scale < 1e-6] = 1.
    a = (train_x - mu) / scale
    z = (test_x - mu) / scale
    # This prespecified support guard is fitted exclusively on training worlds.
    z = np.clip(z, a.min(axis=0), a.max(axis=0))
    root = np.sqrt(w)
    a = a * root[:, None]
    center = np.average(train_y, axis=0, weights=w) if intercept else np.zeros(train_y.shape[1:])
    gram = a.T @ a
    eigen = np.maximum(np.linalg.eigvalsh(gram), 0.)
    target = min(slopes, max(.1, float(np.count_nonzero(eigen > 1e-8)) - .5))
    lo, hi = 1e-8, 1e10
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if np.sum(eigen / (eigen + mid)) > target:
            lo = mid
        else:
            hi = mid
    penalty = np.sqrt(lo * hi)
    centered = train_y - center
    rhs = a.T @ (centered * root[:, None] if centered.ndim == 2 else centered * root)
    coef = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), rhs)
    return z @ coef + center, dict(alpha=float(penalty), slopes_df=float(np.sum(eigen / (eigen + penalty))))


def response_operator(train, test, even=False):
    """Predict [R1,J3] with R(h,0)=0; optionally add the ||e||^2 basis.

    Both response variants use eight effective slopes. The even term represents
    finite-pulse shared-sign response, without claiming a full Taylor Hessian.
    """
    valid = [r for r in train if r["response_available"]]
    if len(valid) < 4:
        return np.zeros((len(test), 14))
    x = np.stack([r["state"] for r in valid])
    z = np.stack([r["state"] for r in test])
    w = weights(valid)
    mu = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    scale[scale < 1e-6] = 1.
    a = (x - mu) / scale
    b = np.clip((z - mu) / scale, a.min(axis=0), a.max(axis=0))
    pca = PCA(n_components=min(4, len(valid) - 1, x.shape[1]), svd_solver="full").fit(a)
    a = np.c_[np.ones(len(a)), pca.transform(a)]
    b = np.c_[np.ones(len(b)), pca.transform(b)]
    pulse = np.stack([r["pulse"] for r in valid]) / .1
    pulse_test = np.stack([r["pulse"] for r in test]) / .1
    if even:
        pulse = np.c_[pulse, np.sum(pulse ** 2, axis=1)]
        pulse_test = np.c_[pulse_test, np.sum(pulse_test ** 2, axis=1)]
    a = (a[:, :, None] * pulse[:, None, :]).reshape(len(a), -1)
    b = (b[:, :, None] * pulse_test[:, None, :]).reshape(len(b), -1)
    target = np.stack([np.r_[r["r1"], r["j3"]] for r in valid])
    pred, _ = ridge(a, target, b, w, intercept=False)
    pred[:, :7] = np.clip(pred[:, :7], -2., 2.)
    # Three queries with at most the native 0.05 s interval; actual intervals
    # are verified when extracting the recorded response.
    pred[:, 7:] = np.clip(pred[:, 7:], -.3, .3)
    pred[np.linalg.norm(pulse_test, axis=1) == 0] = 0.
    return pred


def nested_response(train, even=False):
    result = np.zeros((len(train), 14))
    for task in sorted({r["task"] for r in train}):
        keep = [i for i, r in enumerate(train) if r["task"] == task]
        inner = [r for r in train if r["task"] != task]
        result[keep] = response_operator(inner, [train[i] for i in keep], even=even)
    return result


def features(rows, method, predicted):
    base = np.stack([np.r_[r["state"], r["pulse"] / .1] for r in rows])
    if method == "observable_value":
        return base
    if method in ("physical_teacher_value", "teacher_r1", "teacher_j3"):
        base = np.c_[base, np.stack([r["physical_teacher"] for r in rows])]
    if method == "physical_teacher_value":
        return base
    if method.startswith("student"):
        return np.c_[base, predicted[:, :7] if method.endswith("r1") else predicted[:, 7:]]
    return np.c_[base, np.stack([r["r1"] if method.endswith("r1") else r["j3"] for r in rows])]


def fit_methods(train, test, target):
    train_response = nested_response(train)
    test_response = response_operator(train, test)
    train_even = nested_response(train, even=True)
    test_even = response_operator(train, test, even=True)
    w = weights(train)
    y = np.array([r[target] for r in train])
    pred, capacity = {}, {}
    for key in METHODS:
        train_kernel = train_even if key.startswith("student_even") else train_response
        test_kernel = test_even if key.startswith("student_even") else test_response
        pred[key], capacity[key] = ridge(features(train, key, train_kernel), y,
                                         features(test, key, test_kernel), w)
        if target == "utility":
            pred[key] = np.clip(pred[key], -2., 1.)
        # A censored response query cannot be treated as a measured zero.
        # Teacher comparisons use the physical-only fallback on these rows.
        if key.startswith("teacher"):
            unavailable = np.array([not r["response_available"] for r in test])
            pred[key][unavailable] = pred["physical_teacher_value"][unavailable]
    for key in ("constant", "zero"):
        pred[key] = np.full(len(test), np.average(y, weights=w) if key == "constant" else 0.)
    zero = np.array([np.linalg.norm(r["pulse"]) == 0 for r in test])
    for values in pred.values():
        values[zero] = 0.
    return pred, capacity, np.c_[test_response, test_even]


def load_rows(folder, plan):
    data, manifests, missing = [], [], []
    for item in plan["worlds"]:
        ep = item["case"]["episode"]
        source = baseline_path(ep)
        base = read(source)
        for cp in item["checkpoints"]:
            cut = cp["step"]
            leaf = folder / ep / f"cut{cut:03d}"
            if not (leaf / "PAIR.json").exists():
                missing.append(dict(world_id=ep, checkpoint=cut))
                continue
            pair = json.loads((leaf / "PAIR.json").read_text())
            assert pair["completed"] and pair["terminal_evaluated"] and pair["duration"] == 1
            branches = {p.name: read(p) for p in leaf.glob("*.json.gz")}
            assert len(branches) == 16
            no = branches["noop_closed_r0.json.gz"]
            nf = branches["noop_fixed_r0.json.gz"]
            assert no["success"] == nf["success"] == base["success"]
            for mode in ("closed", "fixed"):
                a, b = (branches[f"noop_{mode}_r{j}.json.gz"] for j in (0, 1))
                assert a["rows"] == b["rows"] and a["success"] == b["success"]
            state = context(base["rows"], cut)
            for arm in ARMS:
                c, f = (branches[f"{arm}_{mode}_r0.json.gz"] for mode in ("closed", "fixed"))
                assert c["witness"] == f["witness"] == no["witness"]
                assert c["rows"][0]["sent"] == f["rows"][0]["sent"]
                assert c["rows"][0]["physics_post"] == f["rows"][0]["physics_post"]
                pulse = np.asarray(c["rows"][0]["sent"][:3]) - no["rows"][0]["sent"][:3]
                response = []
                dt = []
                for k in (1, 2, 3):
                    if k < len(c["rows"]) and k < len(no["rows"]):
                        response.append(np.asarray(c["rows"][k]["policy_query"]) - no["rows"][k]["policy_query"])
                        dt.append(no["rows"][k]["pre"]["time"] - no["rows"][k - 1]["pre"]["time"])
                available = len(response) == 3
                if available:
                    assert np.allclose(dt, .05, atol=1e-9, rtol=0)
                rr = np.stack(response) if available else np.zeros((3, 7))
                integral = np.sum(rr * np.asarray(dt)[:, None], axis=0) if available else np.zeros(7)
                first = c["rows"][0]
                no_first = no["rows"][0]
                pre = first["pre"]
                geometry = np.r_[np.asarray(pre["target"][:3]) - pre["eef"],
                                 np.asarray(pre["goal"][:3]) - pre["target"][:3],
                                 float(pre["grasp"]),
                                 np.asarray(first["actual_eef_after"]) - no_first["actual_eef_after"],
                                 first["contact_count"] - no_first["contact_count"]]
                # Physical progress after early termination has an explicitly
                # absorbing extension. It does not require stepping a done env.
                def at12(branch):
                    return branch["rows"][min(11, len(branch["rows"]) - 1)]["progress_mm"]
                y = at12(c) - at12(no) - at12(f) + at12(nf)
                gain = int(c["success"]) - int(no["success"])
                row = dict(world_id=ep, task=item["case"]["task"], cohort=item["cohort"],
                           checkpoint=cut, arm=arm, noop_success=no["success"], success=c["success"],
                           gain=gain, utility=1. if gain > 0 else -2. if gain < 0 else 0.,
                           interaction12_mm=float(y), pulse=pulse, state=state,
                           physical_teacher=geometry, response_available=available,
                           r1=rr[0], j3=integral,
                           delayed_nonzero=bool(available and np.linalg.norm(rr[0]) <= 1e-9
                                                and np.linalg.norm(rr[1:]) > 1e-9),
                           terminal_interaction=int(c["success"]) - int(f["success"]),
                           early_terminal_before12=any(len(b["rows"]) < 12 for b in (c, f, no, nf)),
                           state_last_allowed_step=cut,
                           actual_first_eef_mm=1000 * float(np.linalg.norm(
                               np.asarray(first["actual_eef_after"]) - no_first["actual_eef_after"])))
                data.append(row)
            for p in sorted(leaf.glob("*")):
                if p.is_file():
                    manifests.append(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return data, manifests, missing


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def selection(rows, predictions, bounds, method, guarded):
    selected = []
    for ep in sorted({r["world_id"] for r in rows}):
        candidates = [i for i, r in enumerate(rows) if r["world_id"] == ep]
        choice = None
        for cut in sorted({rows[i]["checkpoint"] for i in candidates}):
            at_cut = [i for i in candidates if rows[i]["checkpoint"] == cut]
            i = max(at_cut, key=lambda j: (predictions[j], -ARMS.index(rows[j]["arm"])))
            lower = predictions[i] - (bounds[i] if guarded else 0.)
            if lower > 0. and np.linalg.norm(rows[i]["pulse"]) > 0:
                choice = i
                break
        first = rows[candidates[0]]
        selected.append(dict(world_id=ep, task=first["task"], cohort=first["cohort"],
                             method=method, guarded=guarded, selected_checkpoint=rows[choice]["checkpoint"] if choice is not None else None,
                             selected_arm=rows[choice]["arm"] if choice is not None else "noop",
                             gain=rows[choice]["gain"] if choice is not None else 0,
                             edited=choice is not None))
    return selected


def evaluate(rows, dest):
    tasks = sorted({r["task"] for r in rows})
    if len(tasks) < 3:
        write_json(dest / "EVALUATION_PENDING.json", dict(reason="At least three tasks required; no pooled training score substituted."))
        return
    predictions = {target: {m: np.zeros(len(rows)) for m in METHODS + ("zero", "constant")}
                   for target in ("interaction12_mm", "utility")}
    bounds = {m: np.full(len(rows), np.inf) for m in METHODS}
    student = np.zeros((len(rows), 28))
    fold_meta = []
    for held in tasks:
        indices = [i for i, r in enumerate(rows) if r["task"] == held]
        train = [r for r in rows if r["task"] != held]
        test = [rows[i] for i in indices]
        for target in predictions:
            pred, capacity, student_response = fit_methods(train, test, target)
            for m in pred:
                predictions[target][m][indices] = pred[m]
            if target == "utility":
                student[indices] = student_response
                fold_meta.append(dict(held_out_task=held, value_model_capacity=capacity))
        # Calibration also excludes the outer held-out task. Full response
        # fitting is repeated inside each calibration fold, avoiding leakage.
        calibration = {m: defaultdict(list) for m in METHODS}
        for inner_held in sorted({r["task"] for r in train}):
            inner_train = [r for r in train if r["task"] != inner_held]
            inner_test = [r for r in train if r["task"] == inner_held]
            pred, _, _ = fit_methods(inner_train, inner_test, "utility")
            for m in METHODS:
                for i, r in enumerate(inner_test):
                    calibration[m][r["world_id"]].append(float(pred[m][i] - r["utility"]))
        for m in METHODS:
            maxima = [max(v) for v in calibration[m].values()]
            bounds[m][indices] = max(0., float(np.quantile(maxima, .8, method="higher")))
        print("ANALYSIS_FOLD", held, len(train), len(test), flush=True)
    export = []
    for i, r in enumerate(rows):
        row = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
        row.update(pulse=json.dumps(r["pulse"].tolist()), teacher_r1=json.dumps(r["r1"].tolist()),
                   teacher_j3=json.dumps(r["j3"].tolist()), student_r1=json.dumps(student[i, :7].tolist()),
                   student_j3=json.dumps(student[i, 7:14].tolist()),
                   student_even_r1=json.dumps(student[i, 14:21].tolist()),
                   student_even_j3=json.dumps(student[i, 21:28].tolist()))
        for target, models in predictions.items():
            for m, values in models.items():
                row[f"{target}__{m}"] = float(values[i])
        for m in METHODS:
            row[m + "__overestimate_guard"] = float(bounds[m][i])
        export.append(row)
    dump_csv(dest / "response_value_task_oof.csv", export)
    choices = []
    for m in METHODS:
        for guarded in (False, True):
            choices.extend(selection(rows, predictions["utility"][m], bounds[m], m, guarded))
    for arm in ("toward", "away", "random0", "random1"):
        for ep in sorted({r["world_id"] for r in rows}):
            world = [r for r in rows if r["world_id"] == ep]
            r = min((r for r in world if r["arm"] == arm), key=lambda r: r["checkpoint"])
            edited = bool(np.linalg.norm(r["pulse"]) > 0)
            choices.append(dict(world_id=ep, task=r["task"], cohort=r["cohort"],
                                method="fixed_" + arm + "_first", guarded=False,
                                selected_checkpoint=r["checkpoint"] if edited else None,
                                selected_arm=arm if edited else "noop", gain=r["gain"], edited=edited))
    dump_csv(dest / "one_edit_online_selections.csv", choices)
    metrics = {}
    for target, models in predictions.items():
        metrics[target] = {}
        for m, values in models.items():
            metrics[target][m] = float(np.average(np.abs(values - [r[target] for r in rows]), weights=weights(rows)))
    selection_summary = {}
    rng = np.random.default_rng(2026112011)
    for method, guarded in sorted({(r["method"], r["guarded"]) for r in choices}):
        group = [r for r in choices if r["method"] == method and r["guarded"] == guarded]
        by_task = defaultdict(list)
        for r in group:
            by_task[r["task"]].append(r["gain"])
        means = np.array([np.mean(v) for _, v in sorted(by_task.items())])
        boot = means[rng.integers(len(means), size=(20000, len(means)))].mean(axis=1)
        selection_summary[method + ("_guarded" if guarded else "_unguarded")] = dict(
            worlds=len(group), rescues=sum(r["gain"] > 0 for r in group),
            harms=sum(r["gain"] < 0 for r in group), net=sum(r["gain"] for r in group),
            edits=sum(r["edited"] for r in group),
            exploratory_task_balanced_gain_interval=[float(means.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))])
    write_json(dest / "TASK_OOF_SUMMARY.json", dict(
        scope="Exploratory supplemental DEV only; no frozen-world results. Teacher variants require virtual simulator branches.",
        metrics_world_balanced_mae=metrics, fold_metadata=fold_meta,
        selection_summary=selection_summary,
        utility="+1 rescue, -2 harm, 0 neutral. Fixed before this new grid's branch outcomes.",
        value_capacity="Eight effective slopes plus intercept for each nonconstant value model.",
        student="Pre-pulse observable state/history and candidate pulse only. Compare state-conditioned odd response and odd-plus-isotropic-even response, both with exact zero-pulse anchor. Train response features are inner task OOF.",
        response_capacity="Both response models use four training state PCs and eight effective slopes per output; value heads also have equal effective capacity.",
        extension_reason="Excluded engineering case has nearly linear physical displacement but shared-sign policy response to opposite pulses. New comparison retains the original odd model and is frozen before new DEV terminal outcomes.",
        rejection="World-max inner-task OOF overestimation quantile 0.8, excluding outer task. Empirical DEV guard with no formal calibration guarantee.",
        selection="At most one edit: scan the four checkpoints in time order; first positive guarded score wins. No maximizing across future checkpoints. This is a one-edit DEV protocol, not the original two-edit closed-loop endpoint.",
        intervals="No independent significance claim from small DEV OOF. Exported per-world choices permit task-cluster auditing.",
        missing_required_comparisons=["Existing risk alarm under shared two-edit budget", "Sequential second-edit rollouts", "Independent frozen primary endpoint", "LIBERO-Object and second VLA"]
    ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, default=OUT / "OPPORTUNITY_PLAN.json")
    p.add_argument("--folder", type=Path, default=OUT / "terminal_d1_fixed6")
    p.add_argument("--out", type=Path, default=OUT / "response_grid_analysis_v2")
    p.add_argument("--contracts-only", action="store_true")
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    rows, manifest, missing = load_rows(a.folder, plan)
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "SOURCE_MANIFEST.json", manifest)
    write_json(a.out / "RESPONSE_EXTRACTION_STATUS.json", dict(
        rows=len(rows), worlds=len({r["world_id"] for r in rows}), missing_checkpoints=missing,
        delayed_response_candidates=sum(r["delayed_nonzero"] for r in rows),
        response_censored_candidates=sum(not r["response_available"] for r in rows),
        early_terminal_before12=sum(r["early_terminal_before12"] for r in rows),
        zero_pulses_retained=int(sum(np.linalg.norm(r["pulse"]) == 0 for r in rows)),
        repeated_noop_and_paired_first_physics="Verified in every completed checkpoint.",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kernel="J3=sum_{k=1..3} delta_next_action[k] * recorded dt; dt=0.05 s verified.",
        labels="12-step progress interaction uses explicitly absorbing early terminal states; full terminal binary effects are unchanged.",
    ))
    if a.contracts_only:
        print("CONTRACTS_VERIFIED", len(rows), "MISSING", len(missing), flush=True)
        return
    if missing:
        raise RuntimeError("The planned matrix is incomplete. Export retained; no OOF or selector score substituted.")
    evaluate(rows, a.out)


if __name__ == "__main__":
    main()
