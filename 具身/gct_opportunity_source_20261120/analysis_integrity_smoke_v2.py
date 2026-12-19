"""Synthetic fixtures for leakage and chronological-selection checks only.

These fixtures are not robot experiments and are never inserted into the DEV
matrix. The report certifies software properties, not predictive performance.
"""
import copy
import json
from pathlib import Path
import numpy as np

from response_grid_analysis_v2 import response_operator, nested_response, fit_methods, selection, ARMS


def main():
    rng = np.random.default_rng(2026112013)
    rows = []
    for task in range(4):
        for world in range(2):
            state = rng.normal(size=12)
            for j, arm in enumerate(ARMS):
                pulse = rng.normal(size=3)
                pulse *= .1 / np.linalg.norm(pulse)
                r1 = np.r_[pulse * state[0], np.zeros(4)]
                rows.append(dict(world_id=f"synthetic_t{task}_w{world}", task=task,
                                 cohort="synthetic_fixture", checkpoint=12, arm=arm,
                                 state=state.copy(), pulse=pulse,
                                 physical_teacher=np.zeros(11), response_available=True,
                                 r1=r1, j3=.15 * r1, utility=float(np.sign(pulse[0])),
                                 gain=int(np.sign(pulse[0])), interaction12_mm=float(pulse[0] * 10)))
    train = [r for r in rows if r["task"] != 3]
    test = [r for r in rows if r["task"] == 3]
    poisoned = copy.deepcopy(test)
    for r in poisoned:
        r.update(r1=np.ones(7) * 999, j3=np.ones(7) * 999, utility=-999., interaction12_mm=999.,
                 physical_teacher=np.ones(11) * 999, response_available=False)
    a = response_operator(train, test)
    b = response_operator(train, poisoned)
    assert np.array_equal(a, b), "Test teacher information leaked into student response"
    assert np.array_equal(response_operator(train, test, even=True), response_operator(train, poisoned, even=True))
    pa, _, _ = fit_methods(train, test, "utility")
    pb, _, _ = fit_methods(train, poisoned, "utility")
    for key in ("observable_value", "student_r1", "student_j3", "student_even_r1", "student_even_j3"):
        assert np.array_equal(pa[key], pb[key]), (key, "Test outcome or teacher leaked into observable value")
    before = nested_response(rows)
    perturbed = copy.deepcopy(rows)
    for r in perturbed:
        if r["task"] == 2:
            r["r1"] = np.ones(7) * 99
            r["j3"] = np.ones(7) * 99
    after = nested_response(perturbed)
    held = np.array([r["task"] == 2 for r in rows])
    assert np.array_equal(before[held], after[held]), "Held-out task response labels leaked into inner response predictions"
    assert np.array_equal(nested_response(rows, even=True)[held], nested_response(perturbed, even=True)[held])
    zero = copy.deepcopy(test)
    for r in zero:
        r["pulse"][:] = 0
    assert np.array_equal(response_operator(train, zero), np.zeros((len(zero), 14)))
    assert np.array_equal(response_operator(train, zero, even=True), np.zeros((len(zero), 14)))
    timeline = [dict(world_id="synthetic_online", task=0, cohort="synthetic_fixture", checkpoint=t,
                     arm="toward", pulse=np.array([.1, 0, 0]), gain=1) for t in (12, 40)]
    picked = selection(timeline, np.array([.1, .9]), np.zeros(2), "synthetic", False)
    assert picked[0]["selected_checkpoint"] == 12, "Selector looked ahead to a better future score"
    report = dict(scope="Synthetic software integrity fixtures only; not empirical robot data.",
                  tests=dict(test_teacher_independence=True, test_outcome_independence=True,
                             inner_task_response_labels_excluded=True, exact_zero_pulse_anchor=True,
                             chronological_first_trigger=True, even_extension_leakage_checks=True), passed=True)
    (Path(__file__).resolve().parent / "ANALYSIS_INTEGRITY_SMOKE_V2.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
