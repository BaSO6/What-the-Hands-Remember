"""Recheck archived task-held-out teacher predictions against trivial baselines.

This is a CPU-only, exploratory reanalysis. Source predictions and labels are
never changed. Confidence intervals resample tasks, with worlds equally weighted
inside tasks; overlapping training folds are a limitation of these intervals.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
F = OUT.parent / "gct_feedback_identification_20261118"


def task_means(rows, key):
    tasks = defaultdict(lambda: defaultdict(list))
    for r in rows:
        tasks[r["task"]][r["episode"]].append(float(r[key]))
    return {
        t: float(np.mean([np.mean(v) for v in worlds.values()]))
        for t, worlds in tasks.items()
    }


def interval(values):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(2026112009)
    boot = x[rng.integers(len(x), size=(20000, len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()), lower=float(np.quantile(boot, .025)),
                upper=float(np.quantile(boot, .975)), tasks=len(x))


def main():
    with (F / "response_task_oof.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 76 and len({r["episode"] for r in rows}) == 32
    for r in rows:
        r["task"] = int(r["task"])
        for k in ("true_mm", "state_only", "state_plus_physical", "state_plus_response"):
            r[k] = float(r[k])
        train = [v for v in rows if int(v["task"]) != r["task"]]
        # World-balanced mean and weighted median fitted on training tasks only.
        counts = defaultdict(int)
        for v in train:
            counts[v["episode"]] += 1
        y = np.asarray([float(v["true_mm"]) for v in train])
        w = np.asarray([1 / counts[v["episode"]] for v in train])
        order = np.argsort(y)
        r["training_mean"] = float(np.average(y, weights=w))
        r["training_median"] = float(y[order][np.searchsorted(np.cumsum(w[order]), .5 * w.sum())])
        r["zero"] = 0.
    variants = ("zero", "training_mean", "training_median", "state_only",
                "state_plus_physical", "state_plus_response")
    for r in rows:
        for key in variants:
            r[key + "_absolute_error"] = abs(r[key] - r["true_mm"])
    metrics = {}
    for key in variants:
        err = key + "_absolute_error"
        metrics[key] = dict(
            candidate_weighted_mae_mm=float(np.mean([r[err] for r in rows])),
            task_world_balanced_mae_mm=float(np.mean(list(task_means(rows, err).values()))),
        )
    comparisons = {}
    for a, b in (("state_plus_response", "state_only"),
                 ("state_plus_response", "state_plus_physical"),
                 ("state_plus_response", "zero"),
                 ("state_plus_response", "training_median")):
        av = task_means(rows, a + "_absolute_error")
        bv = task_means(rows, b + "_absolute_error")
        comparisons[a + "_minus_" + b] = interval([av[t] - bv[t] for t in sorted(av)])
    report = dict(
        scope="Exploratory old32 DEV reanalysis. Teacher uses virtual post-pulse information.",
        n_worlds=32, n_candidates=76, metrics=metrics,
        paired_task_cluster_error_differences_mm=comparisons,
        lower_error_is_better=True,
        uncertainty="Task-cluster bootstrap of already computed OOF errors. Ten tasks; shared OOF training sets remain dependent. No confirmatory coverage guarantee.",
        interpretation="A response teacher improving over a state model is insufficient when it fails to outperform zero and training-only constant predictors.",
        source_sha256=__import__("hashlib").sha256((F / "response_task_oof.csv").read_bytes()).hexdigest(),
    )
    with (OUT / "response_baseline_recheck.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "RESPONSE_BASELINE_RECHECK.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
