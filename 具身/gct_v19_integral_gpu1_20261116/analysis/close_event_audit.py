#!/usr/bin/env python3
"""Read-only event-aligned VLA trajectory and paired branch analysis."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def index(rows):
    key = "step" if "step" in rows[0] else "t"
    steps = [int(row[key]) for row in rows]
    if steps != list(range(steps[0], steps[0] + len(steps))):
        raise ValueError("Nonconsecutive steps")
    return steps[0]


def first_close(rows):
    """-1 opens and +1 closes in the action passed to LIBERO."""
    previous = float(rows[0]["gripper_action"])
    for index, row in enumerate(rows[1:], 1):
        current = float(row["gripper_action"])
        if previous < 0 < current:
            return index
        if current != 0:
            previous = current
    return None


def measures(rows, cut, window=10, post=True):
    if cut < window + 1:
        return None
    prefix = rows[cut - window - 1:cut]
    distance = [1000 * float(r["eef_target_distance_m"]) for r in prefix]
    drift = [b - a for a, b in zip(distance, distance[1:])]
    entropy = [float(r["mean_entropy"]) for r in prefix[1:]]
    signed = sum(h * d for h, d in zip(entropy, drift))
    unaligned = mean(entropy) * sum(drift)
    result = dict(
        distance_mm=distance[-1],
        drift_mm=sum(drift),
        positive_drift_mm=sum(max(0, d) for d in drift),
        entropy_recent=mean(entropy),
        entropy_prefix=mean(float(r["mean_entropy"]) for r in rows[:cut]),
        signed_entropy_drift=signed,
        positive_entropy_drift=sum(h * max(0, d) for h, d in zip(entropy, drift)),
        shuffled_expectation=unaligned,
        signed_coupling_excess=signed - unaligned,
    )
    if post:
        action = rows[cut]
        result.update(close_action_entropy=float(action["mean_entropy"]),
                      close_action_minus_logp=-float(action["sum_logp"]),
                      close_action_neg_min_gap=-float(action["min_bin_gap"]))
        for horizon in (1, 5, 10, 20, 40):
            stop = cut + horizon - 1
            if stop < len(rows):
                r = rows[stop]
                result[f"eef_drift_after_{horizon}_mm"] = (
                    1000 * float(r["eef_target_distance_m"]) - distance[-1])
                result[f"target_goal_drift_after_{horizon}_mm"] = 1000 * (
                    float(r["target_goal_distance_m"]) - float(prefix[-1]["target_goal_distance_m"]))
    if not all(isfinite(v) for v in result.values()):
        raise ValueError("Nonfinite features")
    return result


def record(episode, task, cohort, success, rows):
    assert index(rows) == 0
    cut = first_close(rows)
    if cut is None:
        return dict(episode=episode, task=task, cohort=cohort, success=success, event=None)
    return dict(episode=episode, task=task, cohort=cohort, success=success, event=cut,
                windows={str(w): measures(rows, cut, window=w) for w in (5, 10, 20)})


def concordance(pairs):
    hits = sum(float(a > b) + .5 * float(a == b) for a, b in pairs)
    return dict(wins=hits, pairs=len(pairs), auc=hits / len(pairs) if pairs else None)


def aggregate(records, window):
    active = [r for r in records if r.get("windows", {}).get(window)]
    if not active:
        return {}
    failures = [r for r in active if not r["success"]]
    successes = [r for r in active if r["success"]]
    keys = sorted(set.intersection(*(set(r["windows"][window]) for r in active)))
    out = {}
    for key in keys:
        f = lambda r: r["windows"][window][key]
        pairs = [(a, b) for a in failures for b in successes]
        same_task = [(a, b) for a, b in pairs if a["task"] == b["task"]]
        matched = [(a, b) for a, b in same_task if a["cohort"] == b["cohort"]]
        groups = {(a["task"], a["cohort"]) for a, _ in matched}
        strata = [
            dict(task=task, cohort=cohort,
                 **concordance([(f(a), f(b)) for a, b in matched
                                if (a["task"], a["cohort"]) == (task, cohort)]))
            for task, cohort in sorted(groups)
        ]
        out[key] = dict(
            failure_median=median(map(f, failures)) if failures else None,
            success_median=median(map(f, successes)) if successes else None,
            pooled=concordance([(f(a), f(b)) for a, b in pairs]),
            same_task=concordance([(f(a), f(b)) for a, b in same_task]),
            same_task_and_cohort=concordance([(f(a), f(b)) for a, b in matched]),
            matched_strata=strata,
        )
    return out


def historical(path):
    episodes = defaultdict(list)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if (row["dataset"], row["cohort"]) in {
                ("V17", "new_independent"), ("V18", "new_exploratory"),
            }:
                episodes[row["id"]].append(row)
    return [
        record(episode, int(rows[0]["task"]), rows[0]["dataset"], rows[0]["success"] == "1", rows)
        for episode, rows in sorted(episodes.items())
    ]


def paired_branches(root, episodes):
    pairs = []
    for path in sorted((root / "branches").glob("*/POLICIES.json")):
        directory = path.parent
        no = read(directory / "NOOP_GATE.json")
        if not no.get("complete") or not no.get("repeated_twice"):
            continue
        close = episodes[no["episode"]]["event"]
        for name in ("geometry_stage", "bounded_geometry"):
            arm = read(directory / f"{name}.json")
            if not arm.get("complete") or arm.get("censored"):
                continue
            start = no["cut"]
            assert index(no["rows"]) == index(arm["rows"]) == start
            diff = {}
            for horizon in (1, 5, 10, 20, 40):
                if min(len(no["rows"]), len(arm["rows"])) >= horizon:
                    n, a = no["rows"][horizon - 1], arm["rows"][horizon - 1]
                    diff[str(horizon)] = {
                        field: 1000 * (float(a[field]) - float(n[field]))
                        for field in ("eef_target_distance_m", "target_goal_distance_m")
                    }
            pairs.append(dict(episode=no["episode"], task=no["task"], cut=start, arm=name,
                              first_close_in_cached_baseline=close,
                              steps_relative_to_cached_close=start-close if close is not None else None,
                              native_noop_success=no["success"], native_arm_success=arm["success"],
                              delta=int(arm["success"])-int(no["success"]),
                              physical_deltas_mm=diff))
    return pairs


def v19(root):
    episodes = {}
    for path in sorted((root / "baseline").glob("*.json")):
        base = read(path)
        if base.get("complete") and base.get("cohort") == "new_prospective":
            rec = record(base["episode"], base["task"], "V19", base["success"], base["rows"])
            rec["stress_m"] = base["case"]["stress_m"]
            episodes[base["episode"]] = rec
    if not episodes:
        raise SystemExit(f"No completed V19 prospective baselines in {root}")
    return list(episodes.values()), paired_branches(root, episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--historical", type=Path)
    inputs.add_argument("--v19-root", type=Path)
    args = parser.parse_args()
    records, branches = ((historical(args.historical), []) if args.historical
                         else v19(args.v19_root))
    print(json.dumps(dict(
        independent_episodes=len(records),
        outcome_counts=dict(Counter("success" if r["success"] else "failure" for r in records)),
        close_present=sum(r["event"] is not None for r in records),
        primary_window_steps=10,
        exploratory_window_comparisons={str(w): aggregate(records, str(w)) for w in (5, 10, 20)},
        episodes=records,
        paired_geometry_branches=branches,
    ), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
