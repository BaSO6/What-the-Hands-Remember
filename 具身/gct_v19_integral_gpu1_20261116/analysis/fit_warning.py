"""Fit a fixed step-40 entropy model on V16 and evaluate on V19."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("historical_csv", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]

def features(entropy):
    if len(entropy) < 40:
        raise ValueError("A complete 40-action prefix is required")
    prefix = entropy[:40]
    return [sum(prefix) / 40, sum(prefix[-5:]) / 5, sum(max(0, h - .3) for h in prefix) / 40]

historical = pd.read_csv(args.historical_csv, low_memory=False)
train = [(features(g.sort_values("t").mean_entropy.tolist()), 1 - int(g.success.iloc[0]))
         for _, g in historical[historical.dataset == "V16"].groupby("id") if len(g) >= 40]
test = []
for path in sorted((root / "data/worker1/baseline").glob("*.json")):
    episode = json.loads(path.read_text())
    if episode.get("complete"):
        test.append((path.stem, features([r["mean_entropy"] for r in episode["rows"]]),
                     int(not episode["success"])))
x, y = zip(*train)
names, xt, yt = zip(*test)
scaler = StandardScaler().fit(x)
model = LogisticRegression(solver="liblinear").fit(scaler.transform(x), y)
scores = model.predict_proba(scaler.transform(xt))[:, 1]
result = dict(features=["mean_entropy_40", "mean_entropy_last5", "mean_entropy_excess_over_0.3"],
              train_n=len(train), V19_n=len(test), V19_failures=sum(yt),
              V19_AUROC=roc_auc_score(yt, scores), V19_AUPRC=average_precision_score(yt, scores),
              mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), intercept=model.intercept_[0],
              coefficients=model.coef_[0].tolist(),
              predictions=[dict(episode=name, failed=y, score=float(s))
                           for name, y, s in zip(names, yt, scores)])
(root / "analysis/V16_ENTROPY_MODEL.json").write_text(json.dumps(result, indent=2) + "\n")
print({k: v for k, v in result.items() if k.startswith("V19")})
