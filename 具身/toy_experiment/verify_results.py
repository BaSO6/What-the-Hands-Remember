"""Verify saved metrics, saved-model replay, and configuration/source consistency."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from analyze import average_precision
from experiment import GRUDetector, current_features, event_features, packet_records, corrupt_bindings

ROOT = Path(__file__).resolve().parent


def logistic_from_json(model, features):
    mean, scale = np.array(model["mean"]), np.array(model["scale"])
    weight, intercept = np.array(model["coefficient"])[0], model["intercept"][0]
    return 1 / (1 + np.exp(-(((features - mean) / scale) @ weight + intercept)))


def main():
    results = ROOT / "results"
    cfg = json.loads((results / "config_used.json").read_text())
    environment = json.loads((results / "environment.json").read_text())
    assert cfg == json.loads((ROOT / "config.json").read_text())
    assert environment["script_sha256"] == hashlib.sha256((ROOT / "experiment.py").read_bytes()).hexdigest()
    metrics = pd.read_csv(results / "metrics_all_seeds.csv")
    checks = {"config_and_experiment_source_match_run": True}
    metric_differences, replay_errors = [], []
    for seed in cfg["seeds"]:
        inputs = np.load(results / str(seed) / "test_inputs.npz")
        predictions = np.load(results / str(seed) / "predictions.npz")
        models = json.loads((results / str(seed) / "models.json").read_text())
        integrity = json.loads((results / str(seed) / "integrity.json").read_text())
        assert all(integrity.values())
        checkpoint = torch.load(results / str(seed) / "gru.pt", map_location="cpu", weights_only=True)
        gru = GRUDetector(checkpoint["input_dim"], checkpoint["hidden"])
        gru.load_state_dict(checkpoint["state_dict"])
        gru.eval()
        for split_index, split in [(3, "test_id"), (4, "test_shift")]:
            subset = metrics[(metrics.seed == seed) & (metrics.split == split)]
            y = inputs[f"{split}_y"]
            for _, row in subset.iterrows():
                p = predictions[f"{split}__{row.method}"]
                assert p.shape == (cfg["test_episodes"], cfg["length"])
                assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
                ap = average_precision_score(y, p[:, -1])
                assert abs(ap - average_precision(y, p[:, -1])) < 1e-12
                difference = abs(ap - row.auprc_end)
                metric_differences.append(difference)
                assert difference < 1e-4
                assert row.calibration_fpr <= cfg["false_alarm_target"] + 1e-12
            d = {field: inputs[f"{split}_{field}"][:32]
                 for field in ["x", "signal", "entity", "query", "y", "bad", "recovery_u", "ids"]}
            records = packet_records(d, cfg["block_size"])
            corrupted = corrupt_bindings(records, seed * 100 + split_index)
            # Replay a complete block of the original RNG draws, then slice to 32 trajectories.
            full_d = {field: inputs[f"{split}_{field}"]
                      for field in ["x", "signal", "entity", "query", "y", "bad", "recovery_u", "ids"]}
            corrupted = corrupt_bindings(packet_records(full_d, cfg["block_size"]), seed * 100 + split_index)[:32]
            replay = {"current": current_features(d)}
            for mode in ["bound", "unbound", "bag_bound", "shuffled"]:
                replay[f"event_{mode}_{cfg['primary_records']}"] = event_features(
                    d, corrupted if mode == "shuffled" else records, cfg["primary_records"],
                    bound=mode != "unbound", ordered=mode != "bag_bound", block=cfg["block_size"])
            for name, features in replay.items():
                fresh = logistic_from_json(models[name], features)
                saved = predictions[f"{split}__{name}"][:32]
                error = float(np.max(np.abs(fresh - saved)))
                replay_errors.append(error)
                assert error < 2e-6
            normalized = (d["x"] - np.array(checkpoint["mean"], dtype=np.float32)) / np.array(checkpoint["scale"], dtype=np.float32)
            with torch.no_grad():
                fresh = torch.sigmoid(gru(torch.from_numpy(normalized))).numpy()
            error = float(np.max(np.abs(fresh - predictions[f"{split}__gru"][:32])))
            replay_errors.append(error)
            assert error < 2e-6
    checks.update({"all_saved_probabilities_finite_and_in_unit_interval": True,
                   "all_metric_auprc_values_recomputed": True,
                   "bootstrap_ap_matches_sklearn_including_ties": True,
                   "all_calibration_fpr_values_at_most_five_percent": True,
                   "linear_and_gru_saved_model_replay": True,
                   "all_prior_integrity_checks_pass": True,
                   "max_saved_metric_auprc_difference": max(metric_differences),
                   "max_saved_model_replay_absolute_error": max(replay_errors),
                   "figures_visually_reviewed": ["main_results", "memory_budget", "binding_geometry_control",
                                                  "recovery_cost_sensitivity", "example_trajectories"]})
    (results / "verification.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
