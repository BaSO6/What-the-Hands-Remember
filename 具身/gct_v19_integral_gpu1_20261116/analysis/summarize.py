"""Join baseline outcomes and frozen scores. Uses the Python standard library."""
import csv
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
worker = root / "data" / "worker1"
methods = ("integral_joint", "recent5_joint", "persistent_entropy")
rows = []
for path in sorted((worker / "baseline").glob("*.json")):
    base = json.loads(path.read_text())
    if not base.get("complete"):
        continue
    risk = json.loads((worker / "risk" / path.name).read_text())["scores"]["40"]
    paired = worker / "branches" / f"{path.stem}_step0040" / "POLICIES.json"
    row = dict(episode=path.stem, task=base["task"], failed=int(not base["success"]),
               paired_t40=int(paired.is_file()))
    for method in methods:
        row[method] = risk[method]
        row[f"{method}_alert"] = int(risk["alerts"][method])
    rows.append(row)

fails = [row for row in rows if row["failed"]]
passes = [row for row in rows if not row["failed"]]
print(f"Baseline {len(rows)}, failures {len(fails)}, paired T40 {sum(r['paired_t40'] for r in rows)}")
for method in methods:
    auc = mean((a[method] > b[method]) + .5 * (a[method] == b[method])
               for a in fails for b in passes)
    print(f"{method}: AUROC {auc:.3f}, TP {sum(r[method + '_alert'] for r in fails)}, "
          f"FP {sum(r[method + '_alert'] for r in passes)}")
with (root / "analysis" / "V19_EPISODES.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
