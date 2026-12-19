"""Independently audit an exported campaign without importing the robot runtime.

Usage: python audit_snapshot.py SNAPSHOT --initial-observations OBS_ROOT --output OUT
Requires numpy and matplotlib; never contacts the cloud or runs a model.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


METHODS = {
    "baseline": ["dev_baseline_v1", "dev_baseline_more_v1"],
    "signal": ["dev_signal_remove_v1", "dev_signal_remove_more_v1"],
    "random": ["dev_signal_random_v1", "dev_signal_random_more_v1"],
    **{mode: [f"dev_transfer_{mode}_v1"] for mode in
       ["teacher", "sequence", "probabilities", "hidden", "probabilities_hidden"]},
}
LABELS = ["原始基线", "信号方向干预", "随机方向干预", "Teacher",
          "Student：动作序列", "Student：概率", "Student：隐向量", "Student：概率＋隐向量"]


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def exact_p(wins, harms):
    n = wins + harms
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, harms) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--initial-observations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root, obs_root, out = args.snapshot.resolve(), args.initial_observations.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    issues, checks = [], 0

    def check(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            issues.append(message)

    upstream = read(root / "RESULTS_AUDIT.json")
    runs, all_episodes = {}, []
    max_probability_error = 0.0
    for directory in sorted((root / "runs").iterdir()):
        paths = sorted(directory.glob("task*/result.json"))
        if not paths:
            continue
        config, status = read(directory / "run.json"), read(directory / "status.json")
        arguments = config["arguments"]
        expected = set(itertools.product(
            map(int, arguments["tasks"].split(",")),
            map(int, arguments["initial_states"].split(","))))
        episodes = {}
        for path in paths:
            result, metadata = read(path), read(path.parent / "episode.json")
            key = (result["task_id"], result["initial_state_id"])
            check(key not in episodes, f"Duplicate episode: {path}")
            check(result["valid_episode"] and result["error"] is None, f"Runtime error: {path}")
            check(all(result[k] == v for k, v in metadata.items()), f"Metadata mismatch: {path}")
            check(result["task_id"] not in [8, 9], f"Confirmation set used: {path}")
            with np.load(path.parent / "trajectory.npz", allow_pickle=False) as z:
                n = result["steps"]
                check(len(z["step"]) == n and np.array_equal(z["step"], np.arange(n)), f"Step mismatch: {path}")
                check(bool(z["success"].any()) == result["success"], f"Outcome mismatch: {path}")
                check(bool(z["success"][-1]) == result["success"], f"Final outcome mismatch: {path}")
                for field in z.files:
                    data = z[field]
                    if np.issubdtype(data.dtype, np.number):
                        check(bool(np.isfinite(data).all()), f"Non-finite {field}: {path}")
                probs = z["valid_probabilities"]
                error = float(np.max(np.abs(probs.sum(-1) - 1)))
                max_probability_error = max(error, max_probability_error)
                check(error < 1e-5 and bool((probs >= 0).all()), f"Invalid probabilities: {path}")
                check(z["token_ids"].shape == (n, 7), f"Token shape: {path}")
                check(z["sent_action"].shape == (n, 7), f"Action shape: {path}")
            check((path.parent / "rollout.mp4").stat().st_size > 0, f"Missing video: {path}")
            episodes[key] = (result, path)
            all_episodes.append((result, path))
        check(set(episodes) == expected, f"Incomplete acquisition: {directory.name}")
        check(status["status"] == "completed_acquisition", f"Unfinished status: {directory.name}")
        log_rows = jsonl(directory / "episodes.jsonl")
        check(len(log_rows) == len(episodes), f"JSONL length: {directory.name}")
        check(all(row == episodes[(row["task_id"], row["initial_state_id"])][0] for row in log_rows), f"JSONL mismatch: {directory.name}")
        observed = {"episodes": len(episodes), "successes": sum(r["success"] for r, _ in episodes.values()),
                    "runtime_errors": sum(not r["valid_episode"] for r, _ in episodes.values()), "status": status["status"]}
        check(observed == upstream["runs"].get(directory.name), f"Cloud summary mismatch: {directory.name}")
        runs[directory.name] = {**observed, "expected_episodes": len(expected), "episodes_by_key": episodes}

    groups = {}
    for method, names in METHODS.items():
        group = {}
        for name in names:
            for key, item in runs[name]["episodes_by_key"].items():
                check(key not in group, f"Duplicate grouped episode: {method}/{key}")
                group[key] = item
        groups[method] = group
    baseline, pairs = groups["baseline"], {}
    for method, group in groups.items():
        if method == "baseline":
            continue
        check(set(group) == set(baseline), f"Unmatched cases: {method}")
        records = []
        for key in sorted(set(group) & set(baseline)):
            br, bp = baseline[key]
            tr, tp = group[key]
            check(br["seed"] == tr["seed"] and br["instruction"] == tr["instruction"], f"Pair metadata: {method}/{key}")
            with np.load(obs_root / bp.parent.relative_to(root) / "observation_0000.npz") as b, \
                 np.load(obs_root / tp.parent.relative_to(root) / "observation_0000.npz") as t:
                field_equal = {field: bool(np.array_equal(b[field], t[field])) for field in b.files}
                for field, equal in field_equal.items():
                    check(equal, f"Initial {field} differs: {method}/{key}")
            records.append({"task": key[0], "initial_state": key[1], "baseline_success": br["success"],
                            "treated_success": tr["success"], "baseline_steps": br["steps"],
                            "treated_steps": tr["steps"], "initial_fields_equal": field_equal})
        wins = sum(not p["baseline_success"] and p["treated_success"] for p in records)
        harms = sum(p["baseline_success"] and not p["treated_success"] for p in records)
        pairs[method] = {"n": len(records), "improved": wins, "harmed": harms,
                         "paired_exact_two_sided_p": exact_p(wins, harms), "pairs": records}
        cloud_name = "remove" if method == "signal" else method
        cloud = upstream["paired_development_comparisons"][cloud_name]
        check(all(pairs[method][k] == cloud[k] for k in ["n", "improved", "harmed", "paired_exact_two_sided_p"]), f"Paired cloud summary: {method}")

    direct = {}
    for left, right in [("signal", "random"), ("probabilities", "teacher"), ("hidden", "teacher"),
                        ("probabilities_hidden", "probabilities"), ("probabilities_hidden", "hidden")]:
        wins = sum(groups[left][k][0]["success"] and not groups[right][k][0]["success"] for k in baseline)
        harms = sum(not groups[left][k][0]["success"] and groups[right][k][0]["success"] for k in baseline)
        direct[f"{left}_vs_{right}"] = {"n": len(baseline), "improved": wins, "harmed": harms,
                                         "paired_exact_two_sided_p": exact_p(wins, harms)}

    snapshots = list((root / "manifests/code_snapshots").iterdir())
    verified_source_files = 0
    for name, expected_hash in upstream["code_sha256"].items():
        candidates = [directory / name for directory in snapshots if (directory / name).exists()]
        matched = any(hashlib.sha256(p.read_bytes()).hexdigest() == expected_hash for p in candidates)
        check(matched, f"Audit source not archived: {name}")
        verified_source_files += matched

    alignment = read(root / "runs/transfer_expert_v2/summary.json")
    for row in alignment:
        row["relative_KL_reduction"] = 1 - row["after"]["teacher_conditional_KL"] / row["before"]["teacher_conditional_KL"]
    transfer_run = read(root / "runs/transfer_expert_v2/run.json")
    episode_id = lambda p: p.rsplit("_step", 1)[0]
    train_ids = {episode_id(p) for p in transfer_run["train_examples"]}
    holdout_ids = {episode_id(p) for p in transfer_run["holdout_examples"]}
    check(not train_ids & holdout_ids, "Teacher train/holdout demonstration overlap")
    updates = [r for r in jsonl(root / "runs/transfer_expert_v2/student_updates.jsonl") if "predicted_metric_delta" in r]
    derivative_checks = []
    for i, name in enumerate(updates[0]["metric_names"]):
        predicted = np.array([r["predicted_metric_delta"][i] for r in updates])
        actual = np.array([r["actual_metric_delta"][i] for r in updates])
        nonzero = (np.abs(predicted) > 1e-8) & (np.abs(actual) > 1e-8)
        derivative_checks.append({"metric": name, "n": len(updates), "nonzero_comparisons": int(nonzero.sum()),
                                  "same_sign": int((np.sign(predicted[nonzero]) == np.sign(actual[nonzero])).sum()),
                                  "mean_absolute_error": float(np.mean(np.abs(predicted - actual)))})

    record = {
        "snapshot_created_at_utc": upstream["created_at_utc"], "snapshot": str(root),
        "initial_observations": str(obs_root), "checks": checks, "issues": issues,
        "complete_rollouts": len(all_episodes), "runtime_errors": sum(not r["valid_episode"] for r, _ in all_episodes),
        "development_rollouts": sum(len(g) for g in groups.values()),
        "initial_observation_pairs": sum(p["n"] for p in pairs.values()),
        "max_probability_normalization_error": max_probability_error,
        "verified_audit_source_files": verified_source_files,
        "runs": {name: {k: v for k, v in run.items() if k != "episodes_by_key"} for name, run in runs.items()},
        "paired_comparisons": pairs, "direct_comparisons": direct, "alignment": alignment,
        "first_order_metric_checks": derivative_checks,
        "limits": ["Six shared development cases, two tasks, one training seed; exploratory only",
                   "Alignment holdout and behavior evaluation use different task sets",
                   "A reported 6/6 is one rescued case versus the baseline; not established superiority",
                   "Initial observations verified locally; no simulator replay or model inference was rerun locally",
                   "Audit-source hashes verified; earlier training source versions are not all archived"],
    }
    (out / "LOCAL_AUDIT.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    timestamp = dt.datetime.fromisoformat(upstream["created_at_utc"]).astimezone(dt.timezone(dt.timedelta(hours=8)))
    lines = ["# 云端结果的本地复核", "", f"快照时间：{timestamp:%Y-%m-%d %H:%M:%S}（北京时间）。",
             "", "已启动的开发对照和五组 Teacher/Student 评估均完成；这不表示 E00–E11 的全部研究项目已完成。",
             f"本地逐条核验 {len(all_episodes)} 条完整 rollout，另有 9 条动作分支；运行异常 {record['runtime_errors']}。",
             f"检查项 {checks}，不一致 {len(issues)}；42 组配对的初始处理图像、原图、关节位置/速度、执行器、物体位置、proprio 和接触数均已独立比对。",
             "", "## 相同六个开发初态的执行结果", "",
             "| 方法 | 成功 | 基线失败→成功 | 基线成功→失败 |",
             "|---|---:|---:|---:|"]
    for (method, group), label in zip(groups.items(), LABELS):
        n, success = len(group), sum(r["success"] for r, _ in group.values())
        p = pairs.get(method)
        lines.append(f"| {label} | {success}/{n} | {p['improved'] if p else '—'} | {p['harmed'] if p else '—'} |")
    lines += ["", "样本为任务 6、7 各三个初态，随机方向只有一个固定方向。所有上述相对基线的双侧精确配对检验 p=1.0，不能据此断言各方法等效，也不能宣称优效。",
              "信号方向对随机方向的直接比较为 1 胜、1 负；概率和隐向量 Student 各比 Teacher 多成功 1 例。它们恢复的失败初态（任务 7、初态 0），随机干预也能恢复。",
              "", "## 所有失败与伤害案例", "",
              "| 方法 | 本组失败初态 | 相对基线新增伤害 |", "|---|---|---|"]
    case_name = lambda k: f"任务 {k[0]} / 初态 {k[1]}"
    for (method, group), label in zip(groups.items(), LABELS):
        failed = "、".join(case_name(k) for k, (r, _) in sorted(group.items()) if not r["success"]) or "无"
        harmed = "、".join(case_name(k) for k, (r, _) in sorted(group.items()) if baseline[k][0]["success"] and not r["success"]) or "无"
        lines.append(f"| {label} | {failed} | {harmed} |")
    lines += ["", "## 内部对齐与执行收益", "",
              "| Student 经验格式 | 留出条件 KL：更新前 | 更新后 | 降幅 | 开发执行成功 |",
              "|---|---:|---:|---:|---:|"]
    for row in alignment:
        before, after = row["before"]["teacher_conditional_KL"], row["after"]["teacher_conditional_KL"]
        success = sum(r["success"] for r, _ in groups[row["mode"]].values())
        lines.append(f"| {row['mode']} | {before:.8f} | {after:.8f} | {row['relative_KL_reduction']:.1%} | {success}/6 |")
    lines += ["", "组合格式的 KL 降幅最大（约 80.5%），实际执行为 5/6，并在任务 7、初态 2 引入伤害；概率、隐向量各为 6/6。因此，在本轮数据中，内部更像 Teacher 没有对应更高的开发成功数。",
              "对齐检查用任务 0、1 的六个留出状态，执行用任务 6、7 的六个初态；两者并非同一状态上的因果对照。留出条件 token 一致率更新前后均为 100%，不代表闭环整段轨迹相同。",
              "Teacher 在本次开发执行中与基线同为 5/6，不能预设 Teacher 已经更强。四种经验的字节预算尚未匹配。",
              "", "## 中间量的一阶预测检查", "",
              "| 中间量 | 非零预测与非零实测同号 / 可比次数 | 平均绝对误差 |", "|---|---:|---:|"]
    for row in derivative_checks:
        lines.append(f"| {row['metric']} | {row['same_sign']}/{row['nonzero_comparisons']} | {row['mean_absolute_error']:.6g} |")
    lines += ["", "仅每种格式首末更新各一次，共八次检查。多处预测与实测方向不一致，尚不能把一阶式直接当成已验证的经验传递指标。下一轮应先核对数值精度、更新尺度和测量位置；当前数据不能确定是哪一项导致误差。",
              "", "## 研究结论与后续优先级", "",
              "1. E06：信号方向目前没有超过随机方向；保留失败和伤害案例。",
              "2. E08：概率、隐向量是值得扩大验证的候选；6/6 只比基线多恢复一个初态，还未建立稳定收益。下一轮冻结规则，在更多开发初态、种子上同时比较基线、Teacher、四种 Student 和随机对照。",
              "3. E01–E05、E10：已有诊断量、路径干预和记录；预测未来失败、真实物理意义和一阶近似准确性仍需独立验证。",
              "4. E07：九条分支和 oracle 重加权不等于可部署的在线风险修正。E09 是固定历史数据上的更新，尚未形成生成新数据的多轮闭环。E11 的图仍为经验关联图。",
              "5. 多骨干、响应算子、输入记忆注入、32/128/512 KiB 预算对照及独立确认均未完成。任务 8、9 在本快照中保持未运行。",
              "", "## 复核材料", "",
              "`LOCAL_AUDIT.json` 保存全部逐例配对、直接方法比较和数值检查。`paired_outcomes.png` 展示逐例成功/失败及步数。",
              f"审计脚本当前版本对应的 {verified_source_files} 个源文件已逐项匹配快照哈希；这不补足早期未保存的源码版本。",
              "原始下载包与补取的完整包分开保留。初始观测来自补充导出，因为原报告脚本会排除 observation_*.npz。未重训模型、未调用付费模型 API。"]
    if issues:
        lines += ["", "## 发现的不一致", "", *[f"- {issue}" for issue in issues]]
    (out / "LOCAL_RESULTS_zh.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    keys = sorted(baseline)
    matrix = np.array([[groups[m][k][0]["success"] for m in groups] for k in keys])
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    fig.patch.set_facecolor("#fafbfc")
    ax.imshow(matrix, cmap=ListedColormap(["#e8a19a", "#9fd6c4"]), vmin=0, vmax=1, aspect="auto")
    english = ["Baseline", "Signal", "Random", "Teacher", "Sequence", "Probabilities", "Hidden", "Prob. + hidden"]
    columns = [f"{label}\n{sum(r['success'] for r, _ in group.values())}/6" for label, group in zip(english, groups.values())]
    ax.set_xticks(np.arange(len(groups)), columns, fontsize=10)
    ax.set_yticks(np.arange(len(keys)), [f"Task {k[0]} / init {k[1]}" for k in keys], fontsize=10)
    for i, key in enumerate(keys):
        for j, method in enumerate(groups):
            r = groups[method][key][0]
            ax.text(j, i, ("S" if r["success"] else "F") + f" · {r['steps']}", ha="center", va="center", fontsize=10, color="#18332d")
    ax.set_xticks(np.arange(-.5, len(groups), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Paired development outcomes: identical initial observations", loc="left", fontsize=15, pad=20)
    fig.legend(handles=[Patch(color="#9fd6c4", label="Success (S)"), Patch(color="#e8a19a", label="Failure (F)")],
               loc="lower left", bbox_to_anchor=(.12, .03), ncol=2, frameon=False)
    fig.text(.49, .052, "Cell: outcome · control steps | 6 cases / 2 tasks / exploratory", fontsize=9, color="#53626a")
    fig.subplots_adjust(left=.13, right=.98, top=.83, bottom=.23)
    fig.savefig(out / "paired_outcomes.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"checks": checks, "issues": issues, "rollouts": len(all_episodes),
                      "initial_pairs": record["initial_observation_pairs"], "report": str(out / "LOCAL_RESULTS_zh.md")}, ensure_ascii=False))
    raise SystemExit(bool(issues))


if __name__ == "__main__":
    main()
