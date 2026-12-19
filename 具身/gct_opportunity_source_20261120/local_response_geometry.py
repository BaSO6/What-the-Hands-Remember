"""Identify finite-pulse local response geometry on DEV checkpoints only.

Reports linearity failures and unidentified zero-budget states explicitly.
This is a simulator-teacher diagnostic; it does not execute a correction.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ARMS = ("toward", "away", "tangent_pos", "tangent_neg", "random0", "random1")


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def operator(x, y):
    coef, _, rank, singular = np.linalg.lstsq(x, y, rcond=1e-10)
    error = np.linalg.norm(x @ coef - y, axis=1)
    errors, zero_errors = [], []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        local, _, local_rank, _ = np.linalg.lstsq(x[keep], y[keep], rcond=1e-10)
        errors.append(float(np.linalg.norm(x[i] @ local - y[i])) if local_rank == 3 else None)
        zero_errors.append(float(np.linalg.norm(y[i])))
    pairwise = {}
    radius = float(np.linalg.norm(x[0]))
    for name, p, n in (("task_axis", 0, 1), ("tangent_axis", 2, 3)):
        assert np.allclose(x[p], -x[n], atol=1e-12, rtol=0)
        denominator = float(np.linalg.norm(y[p]) + np.linalg.norm(y[n]))
        pairwise[name] = dict(
            directional_odd_derivative=((y[p] - y[n]) / (2 * radius)).tolist(),
            directional_even_curvature=((y[p] + y[n]) / radius ** 2).tolist(),
            even_fraction=float(np.linalg.norm(y[p] + y[n]) / denominator) if denominator > 1e-12 else None)
    return dict(rank=int(rank), singular_values=singular.tolist(),
                condition_number=float(singular[0] / singular[-1]) if rank == 3 else None,
                jacobian=coef.T.tolist(), mean_in_sample_l2=float(error.mean()),
                leave_direction_out_errors=errors, zero_predictor_errors=zero_errors,
                leave_direction_out_mean_l2=float(np.mean([v for v in errors if v is not None])) if any(v is not None for v in errors) else None,
                zero_mean_l2=float(np.mean(zero_errors)), antipodal_diagnostics=pairwise)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=OUT / "terminal_d1_fixed6")
    p.add_argument("--out", type=Path, default=OUT / "local_geometry_analysis")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for path in sorted(a.folder.glob("*/cut*/PAIR.json")):
        pair = json.loads(path.read_text())
        assert pair["completed"] and pair["duration"] == 1 and pair["terminal_evaluated"]
        no = read(path.parent / "noop_closed_r0.json.gz")
        x, direct, r1, j3 = [], [], [], []
        available = True
        for arm in ARMS:
            b = read(path.parent / (arm + "_closed_r0.json.gz"))
            x.append(np.asarray(b["rows"][0]["sent"][:3]) - no["rows"][0]["sent"][:3])
            direct.append(1000 * (np.asarray(b["rows"][0]["actual_eef_after"]) - no["rows"][0]["actual_eef_after"]))
            if len(b["rows"]) < 4 or len(no["rows"]) < 4:
                available = False
                continue
            d, dt = [], []
            for k in (1, 2, 3):
                d.append(np.asarray(b["rows"][k]["policy_query"]) - no["rows"][k]["policy_query"])
                dt.append(no["rows"][k]["pre"]["time"] - no["rows"][k - 1]["pre"]["time"])
            assert np.allclose(dt, .05, atol=1e-9, rtol=0)
            r1.append(d[0])
            j3.append(np.sum(np.asarray(d) * np.asarray(dt)[:, None], axis=0))
        x = np.stack(x)
        radius = np.linalg.norm(x, axis=1)
        assert np.max(radius) - np.min(radius) < 1e-12
        row = dict(world_id=pair["world_id"], task=pair["task"], cohort=pair["cohort"],
                   checkpoint=pair["checkpoint"], radius=float(radius[0]),
                   measured_response_available=available, identifiable=False,
                   status="zero_budget_unidentified", operators={})
        if np.max(radius) > 1e-10:
            row["operators"]["eef_direct_mm"] = operator(x, np.stack(direct))
            row["identifiable"] = row["operators"]["eef_direct_mm"]["rank"] == 3
            row["status"] = "identified_finite_pulse_geometry" if row["identifiable"] else "rank_deficient"
            if available:
                row["operators"]["policy_r1"] = operator(x, np.stack(r1))
                row["operators"]["policy_j3_action_seconds"] = operator(x, np.stack(j3))
        rows.append(row)
    result = dict(
        scope="Finite-pulse simulator teacher on observed DEV checkpoints. No intervention policy or terminal benefit inferred from fit quality.",
        checkpoints=len(rows), zero_budget=sum(r["status"] == "zero_budget_unidentified" for r in rows),
        rank_deficient=sum(r["status"] == "rank_deficient" for r in rows),
        identified=sum(r["identifiable"] for r in rows), rows=rows,
        interpretation="EEF physical linearity and policy-response linearity are separately checked. Leave-one-direction-out error must beat zero before treating a local Jacobian as useful.",
        assumptions="Ordinary least squares with zero response at zero pulse. Two antipodal pairs identify directional even/odd terms, not a full Hessian. Finite action-token jumps can invalidate a smooth local model.",
        units=dict(eef_direct_mm="millimetres / normalized action", policy_r1="normalized action / normalized action", policy_j3_action_seconds="action-seconds / normalized action"),
        future_method="Only after this diagnostic and cross-task student validation, test a bounded correction using the learned response operator. No correction is executed by this script.")
    (a.out / "LOCAL_RESPONSE_GEOMETRY.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
