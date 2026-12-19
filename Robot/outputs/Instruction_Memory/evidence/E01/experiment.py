"""Reproducible CPU toy study. See PROTOCOL.md before interpreting results."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parent
RECORD = np.dtype([("time", "<u2"), ("entity", "u1"), ("n", "u1"),
                   ("sum", "<f4"), ("last", "<f4")])


def generate(seed: int, n: int, length: int, shifted: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    bad = rng.integers(0, 2, (n, 2), dtype=np.int8)
    query = rng.integers(0, 2, n, dtype=np.int8)
    start = rng.integers(0, 2, n, dtype=np.int8)
    entity = (start[:, None] + np.arange(length)[None, :]) % 2
    match = entity == query[:, None]
    target_bad = bad[np.arange(n), query]
    amplitude = rng.uniform(0.35, 0.55, (n, 2))
    ramp = np.minimum(1.0, 0.35 + np.arange(length) / 48.0)
    offset = rng.normal(0.0, 0.06, (n, 2)) + rng.normal(0.0, 0.10, (n, 1))
    rho, sigma = (0.55, 1.25) if shifted else (0.25, 1.0)
    noise = np.empty((n, length, 2), dtype=np.float32)
    noise[:, 0] = rng.normal(0, sigma, (n, 2))
    for t in range(1, length):
        noise[:, t] = rho * noise[:, t - 1] + rng.normal(
            0, sigma * np.sqrt(1 - rho * rho), (n, 2))
    truth = bad[:, None, :] * amplitude[:, None, :] * ramp[None, :, None]
    all_signals = truth + offset[:, None, :] + noise
    spike_probability = 0.55 if shifted else 0.30
    for i in range(n):
        if rng.random() < spike_probability:
            obj = rng.integers(0, 2)
            onset = rng.integers(8, length - 8)
            duration = rng.integers(2, 7)
            all_signals[i, onset:onset + duration, obj] += rng.uniform(1.5, 3.0)
    signal = np.take_along_axis(all_signals, entity[:, :, None], axis=2)[:, :, 0]
    fraction = np.broadcast_to(np.arange(length) / (length - 1), (n, length))
    x = np.stack([signal, signal * match, match, fraction, entity,
                  np.broadcast_to(query[:, None], (n, length)),
                  fraction >= 1 / 3, fraction >= 2 / 3], axis=-1).astype(np.float32)
    return {"x": x, "signal": signal.astype(np.float32), "entity": entity,
            "query": query, "y": target_bad.astype(np.int64), "bad": bad,
            "recovery_u": rng.random(n), "seed": seed,
            "ids": seed * 100_000 + np.arange(n, dtype=np.int64)}


def current_features(d: dict) -> np.ndarray:
    x = d["x"]
    return np.stack([x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3],
                     x[:, :, 1] * x[:, :, 3]], axis=-1)


def running_features(d: dict) -> np.ndarray:
    match = d["entity"] == d["query"][:, None]
    values = np.where(match, d["signal"], 0.0)
    count = np.cumsum(match, axis=1)
    total = np.cumsum(values, axis=1)
    mean = total / np.maximum(count, 1)
    z = total / np.sqrt(np.maximum(count, 1))
    return np.stack([mean, z, count / d["signal"].shape[1],
                     d["x"][:, :, 1], d["x"][:, :, 3]], axis=-1)


def cusum(d: dict, drift: float, bound: bool) -> np.ndarray:
    signal = d["signal"]
    match = d["entity"] == d["query"][:, None]
    result = np.zeros_like(signal)
    value = np.zeros(len(signal), dtype=np.float32)
    for t in range(signal.shape[1]):
        updated = np.maximum(0.0, value + signal[:, t] - drift)
        value = np.where(match[:, t], updated, value) if bound else updated
        result[:, t] = value
    return result[:, :, None]


def packet_records(d: dict, block: int) -> np.ndarray:
    n, length = d["signal"].shape
    assert block == 4 and length % block == 0
    records = np.zeros((n, (length // block) * 2), dtype=RECORD)
    for b in range(length // block):
        signal = d["signal"][:, b * block:(b + 1) * block]
        entities = d["entity"][:, b * block:(b + 1) * block]
        for obj in [0, 1]:
            idx = 2 * b + obj
            mask = entities == obj
            records["time"][:, idx] = (b + 1) * block - 1
            records["entity"][:, idx] = obj
            records["n"][:, idx] = np.sum(mask, axis=1)
            records["sum"][:, idx] = np.sum(np.where(mask, signal, 0), axis=1)
            # Exactly two readings per entity in a completed packet.
            last_idx = np.max(np.where(mask, np.arange(block)[None, :], -1), axis=1)
            records["last"][:, idx] = signal[np.arange(n), last_idx]
    assert records.dtype.itemsize == 12
    return records


def corrupt_bindings(records: np.ndarray, seed: int) -> np.ndarray:
    changed = records.copy()
    rng = np.random.default_rng(seed)
    flips = rng.integers(0, 2, (len(records), records.shape[1] // 2))
    flips = np.repeat(flips, 2, axis=1)
    changed["entity"] = records["entity"] ^ flips
    for field in ["time", "n", "sum", "last"]:
        assert np.array_equal(changed[field], records[field])
    assert np.all(changed["entity"][:, 0::2] != changed["entity"][:, 1::2])
    return changed


def event_features(d: dict, records: np.ndarray, capacity: int,
                   bound: bool = True, ordered: bool = True, block: int = 4) -> np.ndarray:
    n, length = d["signal"].shape
    features = np.zeros((n, length, 10), dtype=np.float32)
    for b in range(length // block):
        stop = 2 * (b + 1)
        retained = records[:, max(0, stop - capacity):stop]
        mask = (retained["entity"] == d["query"][:, None]) if bound else np.ones(retained.shape, bool)
        weights = mask * retained["n"]
        count = np.sum(weights, axis=1)
        den = np.maximum(count, 1)
        means = retained["sum"] / retained["n"]
        total = np.sum(np.where(mask, retained["sum"], 0), axis=1)
        mean = total / den
        z = total / np.sqrt(den)
        variation = np.sqrt(np.sum(weights * (means - mean[:, None]) ** 2, axis=1) / den)
        maximum = np.max(np.where(mask, means, -1e6), axis=1)
        maximum = np.where(count > 0, maximum, 0)
        t = retained["time"].astype(np.float32) / length
        tbar = np.sum(weights * t, axis=1) / den
        slope = np.sum(weights * (t - tbar[:, None]) * (means - mean[:, None]), axis=1)
        slope /= np.maximum(np.sum(weights * (t - tbar[:, None]) ** 2, axis=1), 0.02)
        latest_idx = np.max(np.where(mask, np.arange(retained.shape[1])[None, :], -1), axis=1)
        latest = means[np.arange(n), np.maximum(latest_idx, 0)]
        latest = np.where(latest_idx >= 0, latest, 0)
        if not ordered:
            slope = np.zeros_like(slope)
            latest = mean
        values = np.stack([mean, z, variation, maximum, latest, slope, count / length], axis=-1)
        start = (b + 1) * block - 1
        end = min(length, start + block)
        features[:, start:end, :7] = values[:, None, :]
    # The same current fields are supplied to all event-memory variants.
    features[:, :, 7] = d["x"][:, :, 1]
    features[:, :, 8] = d["x"][:, :, 2]
    features[:, :, 9] = d["x"][:, :, 3]
    return features


def fit_linear(features: np.ndarray, y: np.ndarray):
    # Same number of sampled prefixes per trajectory; no trajectory crosses splits.
    indices = np.arange(3, features.shape[1], 4)
    sample = features[:, indices].reshape(-1, features.shape[-1])
    target = np.repeat(y, len(indices))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=250))
    model.fit(sample, target)
    return model


def linear_predict(model, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features.reshape(-1, features.shape[-1]))[:, 1].reshape(features.shape[:2])


def linear_state(model) -> dict:
    scaler, clf = model.steps[0][1], model.steps[1][1]
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coefficient": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(),
            "serialized_numeric_bytes_float64": int(8 * (scaler.mean_.size + scaler.scale_.size + clf.coef_.size + clf.intercept_.size))}


def threshold_for_calibration(scores: np.ndarray, y: np.ndarray, alpha: float) -> float:
    nominal = np.sort(np.max(scores[y == 0], axis=1))
    allowed = int(np.floor(alpha * len(nominal)))
    threshold = float(nominal[len(nominal) - allowed - 1])
    actual = float(np.mean(nominal > threshold))
    assert actual <= alpha + 1e-12
    return threshold


def metrics(scores: np.ndarray, d: dict, threshold: float, cfg: dict) -> dict:
    y = d["y"]
    alarms = scores > threshold
    hit = alarms.any(axis=1)
    first = np.where(hit, alarms.argmax(axis=1), scores.shape[1])
    lead = scores.shape[1] - first
    detected = (y == 1) & hit
    healthy = y == 0
    recovered = np.where(lead >= cfg["recovery_early_lead_steps"],
                         cfg["recovery_success_early"], cfg["recovery_success_late"])
    success_if_alarm = np.where(y == 1, d["recovery_u"] < recovered,
                                d["recovery_u"] >= cfg["healthy_intervention_harm"])
    success = np.where(hit, success_if_alarm, healthy)
    expected_success = np.where(hit, np.where(y == 1, recovered,
                                              1 - cfg["healthy_intervention_harm"]), healthy)
    return {"threshold": threshold, "auprc_end": float(average_precision_score(y, scores[:, -1])),
            "auroc_end": float(roc_auc_score(y, scores[:, -1])),
            "brier_end": float(brier_score_loss(y, scores[:, -1])),
            "episode_fpr": float(hit[healthy].mean()),
            "failure_recall": float(hit[y == 1].mean()),
            "lead_detected_mean": float(lead[detected].mean()) if detected.any() else 0.0,
            "lead_all_failures_mean": float(lead[y == 1].mean()),
            "alarm_rate": float(hit.mean()), "success_no_intervention": float(healthy.mean()),
            "success_after_intervention": float(success.mean()),
            "expected_success_after_intervention": float(expected_success.mean()),
            "expected_completion_cost": float(np.mean(1 - expected_success + cfg["intervention_cost"] * hit)),
            "test_episodes": len(y), "positive_episodes": int(y.sum())}


class GRUDetector(nn.Module):
    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.readout(h).squeeze(-1)


def fit_gru(train: dict, dev: dict, cfg: dict, seed: int, out: Path):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    mean = train["x"].mean(axis=(0, 1))
    scale = train["x"].std(axis=(0, 1))
    scale = np.maximum(scale, 1e-5)
    xt = torch.from_numpy((train["x"] - mean) / scale)
    yt = torch.from_numpy(train["y"].astype(np.float32))
    xd = torch.from_numpy((dev["x"] - mean) / scale)
    yd = torch.from_numpy(dev["y"].astype(np.float32))
    model = GRUDetector(xt.shape[-1], cfg["gru_hidden"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["gru_learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss, best, best_epoch, stale = np.inf, None, 0, 0
    history = []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, cfg["gru_epochs"] + 1):
        model.train()
        losses = []
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(xt), cfg["gru_batch_size"]):
            idx = order[start:start + cfg["gru_batch_size"]]
            optimizer.zero_grad()
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx, None].expand_as(logits))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits = model(xd)
            dev_loss = float(loss_fn(logits, yd[:, None].expand_as(logits)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "development_loss": dev_loss})
        if dev_loss < best_loss - 1e-5:
            best_loss, best, best_epoch, stale = dev_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"  GRU epoch {epoch:02d}: train={np.mean(losses):.4f} dev={dev_loss:.4f}", flush=True)
        if stale >= cfg["gru_patience"]:
            break
    model.load_state_dict(best)
    model.eval()
    torch.save({"state_dict": best, "mean": mean.tolist(), "scale": scale.tolist(),
                "input_dim": xt.shape[-1], "hidden": cfg["gru_hidden"], "selected_epoch": best_epoch}, out / "gru.pt")
    (out / "gru_history.json").write_text(json.dumps(history, indent=2))
    info = {"selected_epoch": best_epoch, "development_loss": best_loss,
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_payload_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "hidden_state_payload_bytes": 4 * cfg["gru_hidden"]}

    def predict(d):
        x = torch.from_numpy((d["x"] - mean) / scale)
        predictions = []
        with torch.no_grad():
            for start in range(0, len(x), 256):
                predictions.append(torch.sigmoid(model(x[start:start + 256])).numpy())
        return np.concatenate(predictions)
    return predict, info


def geometry(records: np.ndarray) -> dict:
    means = (records["sum"] / records["n"]).reshape(-1)
    last = records["last"].reshape(-1)
    times = records["time"].reshape(-1).astype(np.float64) / 96
    embedding = np.stack([means, last, means - last, np.abs(means), times], axis=0)
    embedding /= np.maximum(np.linalg.norm(embedding, axis=0, keepdims=True), 1e-8)
    groups = np.digitize(means, [-0.5, 0.5])
    p, n = embedding.shape
    epsilon = 0.5

    def rate(z):
        return 0.5 * np.linalg.slogdet(np.eye(p) + p / (z.shape[1] * epsilon ** 2) * (z @ z.T))[1]
    total = rate(embedding)
    within = sum(np.mean(groups == j) * rate(embedding[:, groups == j]) for j in np.unique(groups))
    singular = np.linalg.svd(np.cov(embedding), compute_uv=False)
    probabilities = singular / singular.sum()
    rank = np.exp(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15))))
    return {"rate": float(total), "within_group_rate": float(within), "mcr2": float(total - within),
            "effective_rank": float(rank), "epsilon": epsilon, "dimension": p, "nodes": n,
            "numeric_embedding_sha256": hashlib.sha256(embedding.tobytes()).hexdigest()}


def integrity_checks(data: dict, block: int) -> dict:
    names = list(data)
    ids = np.concatenate([data[name]["ids"] for name in names])
    assert len(np.unique(ids)) == len(ids)
    for d in data.values():
        assert np.array_equal(d["y"], d["bad"][np.arange(len(d["y"])), d["query"]])
        assert d["x"].shape[-1] == 8
    original = copy.deepcopy(data["train"])
    future_changed = copy.deepcopy(original)
    cutoff = 39
    future_changed["signal"][:, cutoff + 1:] += 1000
    future_changed["x"][:, cutoff + 1:, :2] += 1000
    original_records = packet_records(original, block)
    future_records = packet_records(future_changed, block)
    for kind in ["bound", "unbound", "shuffled"]:
        a, b = original_records, future_records
        if kind == "shuffled":
            a, b = corrupt_bindings(a, 123), corrupt_bindings(b, 123)
        fa = event_features(original, a, 16, bound=kind != "unbound", block=block)
        fb = event_features(future_changed, b, 16, bound=kind != "unbound", block=block)
        assert np.array_equal(fa[:, :cutoff + 1], fb[:, :cutoff + 1])
    assert np.array_equal(cusum(original, 0.2, True)[:, :cutoff + 1],
                          cusum(future_changed, 0.2, True)[:, :cutoff + 1])
    assert np.array_equal(running_features(original)[:, :cutoff + 1],
                          running_features(future_changed)[:, :cutoff + 1])
    assert geometry(original_records) == geometry(corrupt_bindings(original_records, 123))
    return {"whole_episode_split_disjoint": True, "hidden_label_not_in_input_schema": True,
            "future_perturbation_prefix_invariance": True, "record_size_12_bytes": True,
            "binding_corruption_preserves_node_geometry": True}


def run_seed(seed: int, cfg: dict, output: Path) -> list[dict]:
    started = time.perf_counter()
    out = output / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    specs = [("train", cfg["train_episodes"], False), ("development", cfg["development_episodes"], False),
             ("calibration", cfg["calibration_episodes"], False), ("test_id", cfg["test_episodes"], False),
             ("test_shift", cfg["test_episodes"], True)]
    data = {name: generate(seed * 10 + i, n, cfg["length"], shift) for i, (name, n, shift) in enumerate(specs)}
    checks = integrity_checks(data, cfg["block_size"])
    (out / "integrity.json").write_text(json.dumps(checks, indent=2))
    np.savez_compressed(out / "test_inputs.npz", **{
        f"{split}_{field}": data[split][field]
        for split in ["test_id", "test_shift"]
        for field in ["x", "signal", "entity", "query", "y", "bad", "recovery_u", "ids"]})
    records = {name: packet_records(d, cfg["block_size"]) for name, d in data.items()}
    corrupted = {name: corrupt_bindings(value, seed * 100 + i) for i, (name, value) in enumerate(records.items())}
    geom = {name: geometry(records[name]) for name in ["test_id", "test_shift"]}
    (out / "geometry.json").write_text(json.dumps(geom, indent=2))
    print(f"Seed {seed}: generated disjoint data; integrity checks passed", flush=True)
    rows, models, predictions = [], {}, {}

    def evaluate(name: str, scores: dict, payload: int | None = None):
        threshold = threshold_for_calibration(scores["calibration"], data["calibration"]["y"], cfg["false_alarm_target"])
        calibration_fpr = np.mean(np.max(scores["calibration"][data["calibration"]["y"] == 0], axis=1) > threshold)
        for split in ["test_id", "test_shift"]:
            row = {"seed": seed, "split": split, "method": name,
                   "history_payload_bytes": payload, "calibration_fpr": float(calibration_fpr),
                   **metrics(scores[split], data[split], threshold, cfg)}
            rows.append(row)
            predictions[f"{split}__{name}"] = scores[split].astype(np.float32)

    def linear_method(name: str, features: dict, payload=None):
        model = fit_linear(features["train"], data["train"]["y"])
        scores = {split: linear_predict(model, features[split]) for split in ["calibration", "test_id", "test_shift"]}
        models[name] = linear_state(model)
        evaluate(name, scores, payload)
        return model

    linear_method("current", {name: current_features(d) for name, d in data.items()}, 0)
    linear_method("running_bound", {name: running_features(d) for name, d in data.items()}, 16)
    selected = {}
    for bound, label in [(False, "cusum_pooled"), (True, "cusum_bound")]:
        candidates = []
        for drift in cfg["cusum_drifts"]:
            raw = cusum(data["development"], drift, bound)[:, :, 0]
            threshold = threshold_for_calibration(raw, data["development"]["y"], cfg["false_alarm_target"])
            ydev = data["development"]["y"]
            recall = np.mean(np.max(raw[ydev == 1], axis=1) > threshold)
            ap = average_precision_score(ydev, raw[:, -1])
            candidates.append((float(recall), float(ap), drift))
        drift = max(candidates)[-1]
        selected[label] = drift
        linear_method(label, {name: cusum(d, drift, bound) for name, d in data.items()}, 4)
    (out / "selected_cusum.json").write_text(json.dumps(selected, indent=2))

    gru_predict, gru_info = fit_gru(data["train"], data["development"], cfg, seed, out)
    models["gru"] = gru_info
    gru_scores = {split: gru_predict(data[split]) for split in ["calibration", "test_id", "test_shift"]}
    # Also test the learned recurrent model directly for prefix causality.
    changed = copy.deepcopy(data["test_id"])
    changed["x"][:, 40:, :] += 20
    assert np.allclose(gru_predict(changed)[:, :40], gru_scores["test_id"][:, :40], atol=1e-7)
    checks["gru_future_perturbation_prefix_invariance"] = True
    evaluate("gru", gru_scores, 4 * cfg["gru_hidden"])

    for capacity in cfg["record_budgets"]:
        for mode in ["bound", "unbound", "shuffled", "bag_bound"]:
            used = corrupted if mode == "shuffled" else records
            features = {name: event_features(d, used[name], capacity,
                        bound=mode != "unbound", ordered=mode != "bag_bound", block=cfg["block_size"])
                        for name, d in data.items()}
            name = f"event_{mode}_{capacity}"
            model = linear_method(name, features, 12 * capacity)
            if mode == "bound" and capacity == cfg["primary_records"]:
                changed_features = {split: event_features(data[split], corrupted[split], capacity,
                                    block=cfg["block_size"]) for split in ["calibration", "test_id", "test_shift"]}
                clean_calibration = linear_predict(model, features["calibration"])
                clean_threshold = threshold_for_calibration(clean_calibration, data["calibration"]["y"], cfg["false_alarm_target"])
                # Test-time corruption deliberately keeps the clean threshold.
                for split in ["test_id", "test_shift"]:
                    p = linear_predict(model, changed_features[split])
                    rows.append({"seed": seed, "split": split, "method": "binding_corruption_at_test",
                                 "history_payload_bytes": 12 * capacity,
                                 "calibration_fpr": float(np.mean(clean_calibration[data["calibration"]["y"] == 0].max(axis=1) > clean_threshold)),
                                 **metrics(p, data[split], clean_threshold, cfg)})
                    predictions[f"{split}__binding_corruption_at_test"] = p.astype(np.float32)
    (out / "models.json").write_text(json.dumps(models, indent=2))
    (out / "integrity.json").write_text(json.dumps(checks, indent=2))
    np.savez_compressed(out / "predictions.npz", **predictions)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    (out / "runtime.json").write_text(json.dumps({"seconds": time.perf_counter() - started}, indent=2))
    print(f"Seed {seed}: complete in {time.perf_counter() - started:.1f}s; GRU selected epoch {gru_info['selected_epoch']}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(seeds=[101], train_episodes=120, development_episodes=60,
                   calibration_episodes=100, test_episodes=120, gru_epochs=2,
                   record_budgets=[2, 16], bootstrap_repetitions=30)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["torch_threads"])
    (args.output / "config_used.json").write_text(json.dumps(cfg, indent=2))
    environment = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                   "pandas": pd.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
                   "device": "cpu", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2))
    rows = []
    for seed in cfg["seeds"]:
        rows.extend(run_seed(seed, cfg, args.output))
        pd.DataFrame(rows).to_csv(args.output / "metrics_all_seeds.csv", index=False)
    frame = pd.DataFrame(rows)
    numeric = [c for c in frame.select_dtypes(include=np.number) if c not in ["seed"]]
    summary = frame.groupby(["split", "method"])[numeric].agg(["mean", "std"])
    summary.columns = [f"{name}_{aggregation}" for name, aggregation in summary.columns]
    summary.to_csv(args.output / "summary.csv")
    print("Finished. Saved", args.output / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
