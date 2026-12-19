"""Excluded engineering diagnostic: linear versus odd-plus-even response basis."""
import json
from pathlib import Path
import numpy as np
from local_response_geometry import ARMS, read

OUT = Path(__file__).resolve().parent


def loocv(x, y):
    errors = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        coef, _, rank, _ = np.linalg.lstsq(x[keep], y[keep], rcond=1e-10)
        assert rank == x.shape[1], "Finite-pulse diagnostic is unidentified"
        errors.append(float(np.linalg.norm(x[i] @ coef - y[i])))
    return float(np.mean(errors))


def main():
    path = next((OUT / "terminal_engineering_smoke").glob("*/cut*/PAIR.json"))
    no = read(path.parent / "noop_closed_r0.json.gz")
    pulse, direct, r1, j3 = [], [], [], []
    for arm in ARMS:
        b = read(path.parent / (arm + "_closed_r0.json.gz"))
        pulse.append((np.asarray(b["rows"][0]["sent"][:3]) - no["rows"][0]["sent"][:3]) / .1)
        direct.append(1000 * (np.asarray(b["rows"][0]["actual_eef_after"]) - no["rows"][0]["actual_eef_after"]))
        responses = [np.asarray(b["rows"][k]["policy_query"]) - no["rows"][k]["policy_query"] for k in (1, 2, 3)]
        r1.append(responses[0])
        j3.append(.05 * np.sum(responses, axis=0))
    x = np.stack(pulse)
    even_x = np.c_[x, np.sum(x ** 2, axis=1)]
    metrics = {}
    for key, values in (("physical_mm", direct), ("policy_r1", r1), ("policy_j3", j3)):
        y = np.stack(values)
        metrics[key] = dict(zero_error=float(np.mean(np.linalg.norm(y, axis=1))),
                            linear_loo_error=loocv(x, y),
                            odd_plus_isotropic_even_loo_error=loocv(even_x, y))
    report = dict(scope="One excluded engineering checkpoint; exploratory architecture diagnostic only.", metrics=metrics,
                  basis="[e_x,e_y,e_z,||e||^2]. Exact zero response at e=0; permits same-sign responses to opposite pulses.",
                  limitations="Four versus three local coefficients per output in this diagnostic. A model-capacity-controlled cross-task student comparison is required.")
    (OUT / "ENGINEERING_EVEN_GEOMETRY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
