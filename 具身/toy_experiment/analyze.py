"""Analyze the fixed-run outputs without changing any fitted model or threshold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 180, "svg.fonttype": "none"})
COLORS = {"bound": "#1f658f", "unbound": "#c18321", "shuffled": "#b64d58", "bag_bound": "#4a866c"}


def average_precision(y, scores):
    """Non-interpolated AP with tied scores grouped, matching sklearn."""
    order = np.argsort(-scores, kind="stable")
    ordered_y, ordered_s = y[order], scores[order]
    ends = np.r_[np.flatnonzero(ordered_s[1:] != ordered_s[:-1]), len(y) - 1]
    positives = np.cumsum(ordered_y)[ends]
    increments = np.diff(np.r_[0, positives])
    return float(np.sum(increments * positives / (ends + 1)) / max(1, y.sum()))


def bootstrap_pairs(results, cfg):
    primary = cfg["primary_records"]
    comparisons = [
        (f"event_bound_{primary}", f"event_unbound_{primary}"),
        (f"event_bound_{primary}", f"event_shuffled_{primary}"),
        (f"event_bound_{primary}", "gru"),
        (f"event_bound_{primary}", "running_bound"),
        (f"event_bound_{primary}", f"event_bag_bound_{primary}"),
        (f"event_bound_{primary}", "binding_corruption_at_test"),
        ("running_bound", "current")]
    rows = []
    for split in ["test_id", "test_shift"]:
        cached = []
        for seed in cfg["seeds"]:
            inputs = np.load(results / str(seed) / "test_inputs.npz")
            predictions = np.load(results / str(seed) / "predictions.npz")
            cached.append((inputs[f"{split}_y"],
                           {m: predictions[f"{split}__{m}"][:, -1] for pair in comparisons for m in pair}))
        for comparison_index, (a, b) in enumerate(comparisons):
            rng = np.random.default_rng(90210 + comparison_index + (0 if split == "test_id" else 100))
            observed = np.mean([average_precision(y, p[a]) - average_precision(y, p[b]) for y, p in cached])
            draws = []
            for _ in range(cfg["bootstrap_repetitions"]):
                values = []
                for y, p in cached:
                    idx = rng.integers(0, len(y), len(y))
                    values.append(average_precision(y[idx], p[a][idx]) - average_precision(y[idx], p[b][idx]))
                draws.append(np.mean(values))
            low, high = np.quantile(draws, [0.025, 0.975])
            rows.append({"split": split, "a": a, "b": b, "mean_delta_auprc": observed,
                         "ci_low": low, "ci_high": high,
                         "interpretation": "Episode bootstrap within each seed, conditional on fitted models."})
    return pd.DataFrame(rows)


def save_figure(fig, destination):
    fig.savefig(destination.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_main(frame, cfg, figures):
    k = cfg["primary_records"]
    methods = ["current", "cusum_bound", "running_bound", "gru", f"event_unbound_{k}",
               f"event_bound_{k}", f"event_shuffled_{k}"]
    labels = ["Current observation", "Query-aware CUSUM", "Query running statistics", "GRU",
              f"Unbound event memory ({12*k} B)", f"Bound event memory ({12*k} B)",
              f"Shuffled binding, retrained ({12*k} B)"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.3), sharey=True)
    metrics = [("auprc_end", "End-of-episode AUPRC"), ("failure_recall", "Anytime failure recall"),
               ("episode_fpr", "Realized test false-alarm rate")]
    y = np.arange(len(methods))
    for ax, (metric, title) in zip(axes, metrics):
        for split, offset, color, label in [("test_id", -0.16, "#24678d", "In distribution"),
                                             ("test_shift", 0.16, "#c37b2a", "Sensor shift")]:
            part = frame[frame.split == split].groupby("method")[metric].agg(["mean", "std"]).reindex(methods)
            ax.barh(y + offset, part["mean"], height=0.29, xerr=part["std"],
                    color=color, label=label, capsize=2, alpha=0.93)
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_xlim(0, 1 if metric != "episode_fpr" else 0.4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.15)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[2].axvline(cfg["false_alarm_target"], ls="--", color="black", lw=1, label="Calibration target")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.60, 0.035))
    fig.suptitle("Accumulation and entity binding help in the synthetic task", x=0.60, fontsize=15, y=0.98)
    fig.text(0.60, 0.005, "3 seeds; 2,000 test episodes per seed and condition. Error bars: SD across seeds.\n"
             "Thresholds use separate nominal calibration episodes; shifted-test false alarms are not controlled at 5%.",
             ha="center", va="bottom", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.28, right=0.99, top=0.86, bottom=0.20, wspace=0.12)
    save_figure(fig, figures / "main_results")


def plot_budget(frame, cfg, figures):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True)
    for row, split in enumerate(["test_id", "test_shift"]):
        for col, (metric, title) in enumerate([("auprc_end", "End-of-episode AUPRC"),
                                               ("failure_recall", "Anytime failure recall")]):
            ax = axes[row, col]
            for mode in ["bound", "bag_bound", "unbound", "shuffled"]:
                means, spreads = [], []
                for k in cfg["record_budgets"]:
                    values = frame[(frame.split == split) & (frame.method == f"event_{mode}_{k}")][metric]
                    means.append(values.mean()); spreads.append(values.std())
                means, spreads = np.array(means), np.array(spreads)
                x = 12 * np.array(cfg["record_budgets"])
                ax.plot(x, means, "o-", color=COLORS[mode], lw=1.7, ms=4,
                        label={"bound": "Bound events", "bag_bound": "Bound, order-free",
                               "unbound": "Unbound events", "shuffled": "Shuffled binding"}[mode])
                ax.fill_between(x, means - spreads, means + spreads, color=COLORS[mode], alpha=0.10)
            if metric == "auprc_end":
                for method, color, label in [("running_bound", "#444444", "Running statistics"),
                                               ("gru", "#777777", "GRU")]:
                    value = frame[(frame.split == split) & (frame.method == method)][metric].mean()
                    ax.axhline(value, color=color, linestyle=":" if method == "gru" else "--", lw=1.1, label=label)
            ax.set_xscale("log", base=2)
            ax.set_xticks(12 * np.array(cfg["record_budgets"]), [str(12 * k) for k in cfg["record_budgets"]])
            ax.set_ylim(0.5 if metric == "auprc_end" else 0.0, 1.0)
            ax.set_title(("In distribution" if row == 0 else "Sensor shift") + " | " + title, fontsize=11)
            ax.grid(alpha=0.15)
            if row == 1:
                ax.set_xlabel("Retained event payload (bytes; parameters and working state excluded)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("More retained evidence helps; an explicit ordered graph is not established as necessary", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    save_figure(fig, figures / "memory_budget")


def plot_geometry(frame, cfg, results, figures):
    primary = cfg["primary_records"]
    rates = [json.loads((results / str(seed) / "geometry.json").read_text())["test_id"]["mcr2"] for seed in cfg["seeds"]]
    methods = [f"event_bound_{primary}", f"event_shuffled_{primary}", "binding_corruption_at_test"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    axes[0].bar([0, 1], [np.mean(rates)] * 2, color=[COLORS["bound"], COLORS["shuffled"]], width=0.6)
    axes[0].set_xticks([0, 1], ["Clean node features", "Entity labels shuffled"])
    axes[0].set_ylabel("Node-only coding-rate reduction")
    axes[0].set_title("Identical by construction")
    for x in [0, 1]: axes[0].text(x, np.mean(rates) + 0.01, f"{np.mean(rates):.4f}", ha="center", fontsize=10)
    axes[0].set_ylim(0, np.mean(rates) * 1.25)
    vals = [frame[(frame.split == "test_id") & (frame.method == m)].auprc_end for m in methods]
    axes[1].bar(np.arange(3), [v.mean() for v in vals], yerr=[v.std() for v in vals],
                color=[COLORS["bound"], COLORS["shuffled"], "#a8608f"], capsize=3, width=0.6)
    axes[1].set_xticks(np.arange(3), ["Clean binding", "Shuffled,\nretrained", "Shuffled at test,\nclean model"])
    axes[1].set_ylabel("End-of-episode AUPRC")
    axes[1].set_title("Behavioral prediction changes")
    axes[1].set_ylim(0.5, 1)
    for ax in axes: ax.grid(axis="y", alpha=0.12); ax.set_axisbelow(True)
    fig.suptitle("Numerical node geometry omits separately stored entity bindings", fontsize=13)
    fig.text(0.5, 0.015, "This control concerns the chosen pre-aggregation node diagnostic, not all graph or geometric representations.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save_figure(fig, figures / "binding_geometry_control")


def plot_traces(frame, cfg, results, figures):
    seed = cfg["seeds"][0]
    data = np.load(results / str(seed) / "test_inputs.npz")
    predictions = np.load(results / str(seed) / "predictions.npz")
    y, bad = data["test_id_y"], data["test_id_bad"]
    # Select by hidden scenario only, before checking any model's performance.
    indices = [np.flatnonzero((y == label) & (bad.sum(axis=1) == 1))[0] for label in [1, 0]]
    methods = ["current", "gru", f"event_bound_{cfg['primary_records']}", f"event_unbound_{cfg['primary_records']}"]
    names = ["Current", "GRU", "Bound events", "Unbound events"]
    colors = ["#aaaaaa", "#5c487f", COLORS["bound"], COLORS["unbound"]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for row, idx in enumerate(indices):
        signal, entity = data["test_id_signal"][idx], data["test_id_entity"][idx]
        query = data["test_id_query"][idx]
        for obj, color in [(int(query), "#b94c4e"), (int(1 - query), "#427a98")]:
            mask = entity == obj
            axes[row, 0].scatter(np.flatnonzero(mask), signal[mask], s=13, color=color,
                                 label="Query object" if obj == query else "Other object", alpha=0.75)
        axes[row, 0].axhline(0, color="#888888", lw=0.7)
        axes[row, 0].set_title("Future failure" if y[idx] else "Query succeeds; other object has bad quality")
        axes[row, 0].set_ylabel("Noisy deviation")
        for method, name, color in zip(methods, names, colors):
            scores = predictions[f"test_id__{method}"][idx]
            threshold = frame[(frame.seed == seed) & (frame.split == "test_id") & (frame.method == method)].threshold.iloc[0]
            axes[row, 1].plot(scores, color=color, label=name, lw=1.5)
            axes[row, 1].axhline(threshold, color=color, linestyle=":", lw=0.8, alpha=0.7)
        axes[row, 1].set_title("Prefix-only predictions; dotted lines are method-specific thresholds")
        axes[row, 1].set_ylabel("Predicted terminal-failure probability")
        axes[row, 1].set_ylim(0, 1)
        for ax in axes[row]:
            ax.set_xlim(0, cfg["length"])
            ax.axvline(cfg["length"], color="black", ls="--", lw=1)
            ax.grid(alpha=0.12)
            ax.set_xlabel("Observation step (terminal outcome at step 96)")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9)
    axes[1, 1].legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Two illustrative held-out episodes selected only by their latent scenario", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, figures / "example_trajectories")


def decision_controls(frame, cfg):
    controls = []
    for split in ["test_id", "test_shift"]:
        for seed in cfg["seeds"]:
            row = frame[(frame.seed == seed) & (frame.split == split)].iloc[0]
            good = row.success_no_intervention
            always_success = good * (1 - cfg["healthy_intervention_harm"]) + (1 - good) * cfg["recovery_success_early"]
            controls.extend([
                {"seed": seed, "split": split, "method": "never_intervene", "alarm_rate": 0,
                 "expected_success_after_intervention": good, "expected_completion_cost": 1 - good},
                {"seed": seed, "split": split, "method": "always_intervene_early", "alarm_rate": 1,
                 "expected_success_after_intervention": always_success,
                 "expected_completion_cost": 1 - always_success + cfg["intervention_cost"]}])
    return pd.DataFrame(controls)


def plot_costs(frame, controls, cfg, figures):
    costs = np.linspace(0, 0.8, 161)
    methods = [f"event_bound_{cfg['primary_records']}", "gru", "cusum_bound", "running_bound",
               "always_intervene_early", "never_intervene"]
    labels = ["Bound events", "GRU", "Query-aware CUSUM", "Running statistics", "Always intervene early", "Never intervene"]
    colors = [COLORS["bound"], "#6b5188", "#4f875f", "#777777", "#c08129", "#111111"]
    data = pd.concat([frame, controls], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, split in zip(axes, ["test_id", "test_shift"]):
        for method, label, color in zip(methods, labels, colors):
            part = data[(data.split == split) & (data.method == method)]
            failure = 1 - part.expected_success_after_intervention.mean()
            alarm = part.alarm_rate.mean()
            ax.plot(costs, failure + costs * alarm, color=color, label=label,
                    ls="--" if "intervene" in method else "-", lw=1.5)
        ax.axvline(cfg["intervention_cost"], color="#999999", ls=":", lw=1)
        ax.set_title("In distribution" if split == "test_id" else "Sensor shift")
        ax.set_xlabel("Assumed cost per intervention (failure cost = 1)")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Expected total cost (lower is better)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Toy decision value depends on the assumed recovery mechanism and intervention cost", fontsize=12)
    fig.text(0.5, 0.01, "Post-hoc diagnostic controls; fitted monitors and alarm thresholds are unchanged. Default cost remains 0.08.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save_figure(fig, figures / "recovery_cost_sensitivity")


def make_report(frame, differences, controls, cfg, results, figures):
    k = cfg["primary_records"]
    ids = frame[frame.split == "test_id"].groupby("method").mean(numeric_only=True)
    shifted = frame[frame.split == "test_shift"].groupby("method").mean(numeric_only=True)
    names = {"current": "当前观测", "cusum_pooled": "无对象区分 CUSUM", "cusum_bound": "按目标对象更新 CUSUM",
             "running_bound": "按目标对象累计统计", "gru": "GRU",
             f"event_unbound_{k}": f"无绑定事件记忆（{12*k} B）", f"event_bound_{k}": f"有绑定事件记忆（{12*k} B）",
             f"event_shuffled_{k}": "打乱绑定后重新训练", f"event_bag_bound_{k}": "有绑定但去掉顺序特征",
             "binding_corruption_at_test": "仅测试时打乱绑定", "event_bound_48": "完整事件记忆（576 B）"}

    def table(split):
        lines = ["| 方法 | AUPRC | 失败召回率 | 实际误报率 | 有效提前量（步） |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        part = frame[frame.split == split]
        for method, label in names.items():
            row = part[part.method == method]
            def fmt(col, pct=False):
                factor = 100 if pct else 1
                return f"{row[col].mean()*factor:.1f} ± {row[col].std()*factor:.1f}" if pct else f"{row[col].mean():.3f} ± {row[col].std():.3f}"
            lines.append(f"| {label} | {fmt('auprc_end')} | {fmt('failure_recall',True)}% | {fmt('episode_fpr',True)}% | {row.lead_all_failures_mean.mean():.1f} ± {row.lead_all_failures_mean.std():.1f} |")
        return "\n".join(lines)

    def delta(a, b):
        return differences[(differences.split == "test_id") & (differences.a == a) & (differences.b == b)].iloc[0]
    d_binding = delta(f"event_bound_{k}", f"event_unbound_{k}")
    d_order = delta(f"event_bound_{k}", f"event_bag_bound_{k}")
    geom = [json.loads((results / str(seed) / "geometry.json").read_text())["test_id"] for seed in cfg["seeds"]]
    integrity = [json.loads((results / str(seed) / "integrity.json").read_text()) for seed in cfg["seeds"]]
    assert all(all(checks.values()) for checks in integrity)
    n_total = len(cfg["seeds"]) * (cfg["train_episodes"] + cfg["development_episodes"] + cfg["calibration_episodes"] + 2 * cfg["test_episodes"])
    runtime = sum(json.loads((results / str(seed) / "runtime.json").read_text())["seconds"] for seed in cfg["seeds"])
    best_control = controls[(controls.split == "test_id") & (controls.method == "always_intervene_early")].mean(numeric_only=True)
    models = json.loads((results / str(cfg["seeds"][0]) / "models.json").read_text())
    report = f"""# 失败事件表示 Toy 实验结果

运行日期：2026 年 11 月 5 日。全部模型在本地 CPU 运行。

## 主要发现

本实验支持两个有限结论：**累积弱证据有用，保留证据属于哪个对象也有用。** 当前结果没有建立复杂事件图或严格时间顺序的必要性，也没有验证机器人上的自改进。

- 同分布测试中，当前观测的 AUPRC 为 **{ids.loc['current','auprc_end']:.3f}**，按目标对象累计统计为 **{ids.loc['running_bound','auprc_end']:.3f}**。
- 相同的 {12*k} 字节事件记录预算和相同线性读出容量下，有对象绑定的 AUPRC 为 **{ids.loc[f'event_bound_{k}','auprc_end']:.3f}**，无绑定为 **{ids.loc[f'event_unbound_{k}','auprc_end']:.3f}**。差值为 **{d_binding.mean_delta_auprc:.3f}**，条件配对 bootstrap 95% 区间为 **[{d_binding.ci_low:.3f}, {d_binding.ci_high:.3f}]**。
- 去掉最新事件与趋势特征后，AUPRC 为 **{ids.loc[f'event_bag_bound_{k}','auprc_end']:.3f}**；与有顺序特征的差值仅 **{d_order.mean_delta_auprc:.4f}**，区间为 **[{d_order.ci_low:.4f}, {d_order.ci_high:.4f}]**。这项 toy 不能支持“顺序一定必要”。
- GRU 的 AUPRC 为 **{ids.loc['gru','auprc_end']:.3f}**，完整事件记忆为 **{ids.loc['event_bound_48','auprc_end']:.3f}**。简单累计统计也表现很好，因此不能把结果解释为事件图架构优于通用时序模型。
- 噪声变化后，有绑定事件记忆的实际误报率上升到 **{100*shifted.loc[f'event_bound_{k}','episode_fpr']:.1f}%**；校准集上的 5% 目标没有迁移成测试分布中的保证。

![主要结果](figures/main_results.png)

## 实验设置

共生成 **{n_total:,} 条独立合成轨迹**，每条 96 步，使用 {len(cfg['seeds'])} 个数据与模型种子。每个种子包含 {cfg['train_episodes']:,} 条训练轨迹、{cfg['development_episodes']:,} 条开发轨迹、{cfg['calibration_episodes']:,} 条阈值校准轨迹，以及同分布与噪声变化测试各 {cfg['test_episodes']:,} 条。三个完整训练和评估循环合计约 **{runtime:.1f} 秒**，不含依赖安装、图表和 bootstrap 分析。

两个对象各有隐藏的好/坏抓取质量；目标对象独立指定。传感器交替观测两对象。坏质量产生幅度约 0.35–0.55 的渐进偏差信号，叠加标准差约 1 的相关噪声、偏置与偶发短时脉冲。目标对象的隐藏坏质量决定第 96 步发生终端失败。模型输入只有当前偏差、观测对象、目标对象、阶段和时间，没有隐藏质量或未来结果。

每四步形成每个对象一个事件记录。事件保存时间、对象 ID、样本数、信号和与最后观测值。表示读出使用累计值、均值、波动、最大值、最近事件和趋势。它是**带对象绑定的事件聚合器与线性分类器**，不是完整 GNN 或失败路径推理系统。

无绑定对照聚合同一批记录而不区分对象。打乱绑定对照在已完成的两对象事件包中随机交换 ID，所有节点数值与时间戳保持原样；分别检验重新训练和仅测试时破坏绑定。顺序对照只移除最新事件与趋势特征，仍保留正确对象绑定；它也不等同于对所有时序依赖的穷尽检验。生成机制预先规定了对象身份与结果的关系，本实验检验这种信息在噪声和预算约束下能否被保留和利用。相同记录的保留规则用于隔离绑定效果，不声称它是最优的事件选择策略。

## 同分布结果

下表为三个种子的均值 ± 样本标准差。召回率和误报率按整个轨迹计算。阈值由独立校准集选择，校准集上最多 5% 的成功轨迹报警；下表列出实际测试误报率，而不是把它固定写成 5%。AUPRC 使用第 95 步最后一个可见前缀的风险分数。有效提前量对漏报轨迹记为零，避免只对成功检测样本计算提前量带来的偏差。

{table('test_id')}

## 噪声变化测试

该测试把噪声标准差从 1 提高到 1.25，自相关系数从 0.25 提高到 0.55，并提高短暂脉冲概率。模型、标准化参数和阈值均保持原样。这里检验的是传感噪声变化，不是未见任务组合或真实机器人泛化。召回率提高同时伴随误报大幅增加，不能单独视为改进。

{table('test_shift')}

## 记忆预算与表示结构

一个记录的二进制定义为 uint16 时间、uint8 对象 ID、uint8 计数、float32 信号和、float32 最后值，合计 **12 字节**。预算为 {', '.join(str(12*k) for k in cfg['record_budgets'])} 字节，所有事件对照保存相同记录，只改变绑定或聚合方式。

这是保留历史记录的载荷预算。若实现在线环形缓冲区，索引与未完成事件包还约需 24 字节，工作数组、Python 对象和依赖框架占用另计；本实验使用离线批量提取，但每个前缀只访问当时允许保留的记录。按对象累计统计的核心累计量只需约 16 字节；GRU 的隐藏状态为 {4*cfg['gru_hidden']} 字节，另有 **{models['gru']['parameters']:,} 个参数（{models['gru']['parameter_payload_bytes']:,} 字节 float32 权重）**。跨架构结果不宣称总内存严格相等。

![预算曲线](figures/memory_budget.png)

在这个生成过程中，隐藏质量主要体现在持续均值偏移上，累计统计已能保留大量任务相关信息。这解释了简单基线为何很强，也提示后续应在确实依赖事件顺序或分支前提的环境中检验图结构。

## MCR² 控制

在归一化数值节点编码上计算 coding rate 与 MCR²，分组依据当前可观察偏差区间。对象 ID 单独存储。交换对象 ID 不会改变节点编码矩阵，数值矩阵的 SHA-256 及 MCR² 完全相同；三个种子的同分布节点 MCR² 均值为 **{np.mean([g['mcr2'] for g in geom]):.4f}**。

这是一个刻意设置的诊断盲区：所选的**节点级数值几何指标没有包含对象绑定**。结果支持同时检查结构和下游用途，不能外推成“MCR² 普遍无用”或“所有几何指标都无法预测决策价值”。本轮未用 MCR² 训练模型。

![几何控制](figures/binding_geometry_control.png)

## 假设性干预机制检查

附加 toy 机制规定：提前至少 12 步干预时，坏抓取以 0.8 概率恢复；更晚干预以 0.2 概率恢复；对好抓取干预有 0.03 概率造成失败；每次干预成本为 0.08，失败成本为 1。这些是预先指定的**合成机制参数**，不是测量出的机器人恢复能力。

在原定成本下，有绑定事件记忆的同分布期望成功率为 **{ids.loc[f'event_bound_{k}','expected_success_after_intervention']:.3f}**，期望总成本为 **{ids.loc[f'event_bound_{k}','expected_completion_cost']:.3f}**。为检查是否存在更简单的决策规则，分析阶段额外加入了“始终尽早干预”和“从不干预”两个常数对照，所有已训练监控器与阈值保持不变。始终干预的期望成功率为 **{best_control.expected_success_after_intervention:.3f}**、期望成本为 **{best_control.expected_completion_cost:.3f}**，在该设定下优于这些监控规则。

因此，这一干预 toy **没有建立使用监控器的净决策优势**。恢复成本敏感性图展示了结论随成本变化的情况；我们没有根据测试结果改动默认成本或挑选一个新成本作为主要结果。要验证真正的自改进，需要在仿真器中测量状态—动作对的恢复结果，并加入合理的干预开销。

![干预成本敏感性](figures/recovery_cost_sensitivity.png)

## 完整性检查与局限

- 训练、开发、校准、测试轨迹 ID 无重叠；标准化只拟合训练集；GRU 选轮次只使用开发集。
- 修改第 40 步以后的观测不会改变此前的事件特征、累计统计、CUSUM 或 GRU 输出；检查已通过。
- 对象标签消融保持数值事件矩阵和时间戳不变；每个事件包的对象标签数量保持不变。
- 数据/模型重复只有三个种子。bootstrap 区间在各个种子内部按测试轨迹成对重采样，再平均差值；它们条件于这三组已拟合模型，不覆盖所有训练不确定性。
- 有效性局限于预设的隐藏质量与观测模型。本轮未实现 PCA、字典学习、失败路径分支、自改进记忆更新或真实机器人状态估计。

![示例轨迹](figures/example_trajectories.png)

## 对 proposal 的含义

可以把这轮结果写成预实验：**对象绑定在一个受控、部分可观测的失败预测任务中提供了可测量收益，节点级压缩统计没有表达全部关系信息。**

后续主实验应保留 query-aware CUSUM、累计统计和 GRU 作为强基线，并在实际机器人仿真中构造或收集共享前缀、不同后继事件和恢复动作的轨迹。严格时间顺序的价值、学习出来的图结构、MCR² 正则项是否有帮助，以及经验更新是否改善后续执行，都仍是待检验的问题。

原 proposal 文件保持原样；本报告没有把 toy 结果写成已完成的机器人实验。

## 复现与文件

在本目录中创建 Python 虚拟环境并安装 `requirements-lock.txt` 后执行：

```sh
python experiment.py --output results
python analyze.py --results results
```

`config.json` 与 `PROTOCOL.md` 保存运行前的设计；`results/metrics_all_seeds.csv` 保存每个模型与种子的结果；`results/summary.csv` 保存均值和标准差；`results/paired_bootstrap.csv` 保存配对区间；每个种子目录保存模型权重、线性模型参数、GRU 学习曲线、原始测试输入和预测。图表同时保存 PNG 和 SVG。
"""
    (ROOT / "REPORT_zh.md").write_text(report)
    (ROOT / "proposal_preliminary_note.md").write_text(f"""# Optional preliminary-study paragraph

The following paragraph describes the toy only. It has not been inserted into the proposal.

In a synthetic two-object monitoring task, we tested whether weak noisy observations remain useful when compressed into object-bound event records. Across three seeds and 6,000 in-distribution test episodes, a 192-byte event payload achieved an end-of-episode AUPRC of {ids.loc[f'event_bound_{k}','auprc_end']:.3f}, compared with {ids.loc[f'event_unbound_{k}','auprc_end']:.3f} for an unbound representation using the same records and readout capacity. The paired bootstrap difference was {d_binding.mean_delta_auprc:.3f} (95% interval [{d_binding.ci_low:.3f}, {d_binding.ci_high:.3f}], conditional on the fitted models). Removing order-dependent features had little effect, and query-aware running statistics and a GRU remained strong controls. These findings motivate testing entity binding in the proposed simulator study; they do not establish the necessity of an explicit graph, calibrated performance under sensor shift, or embodied self-improvement.
""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    cfg = json.loads((args.results / "config_used.json").read_text())
    frame = pd.read_csv(args.results / "metrics_all_seeds.csv")
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    diffs = bootstrap_pairs(args.results, cfg)
    diffs.to_csv(args.results / "paired_bootstrap.csv", index=False)
    controls = decision_controls(frame, cfg)
    controls.to_csv(args.results / "posthoc_constant_decision_controls.csv", index=False)
    plot_main(frame, cfg, figures)
    plot_budget(frame, cfg, figures)
    plot_geometry(frame, cfg, args.results, figures)
    plot_traces(frame, cfg, args.results, figures)
    plot_costs(frame, controls, cfg, figures)
    make_report(frame, diffs, controls, cfg, args.results, figures)
    print(diffs.round(4).to_string(index=False))
    print("Saved REPORT_zh.md, five figures (PNG + SVG), and paired confidence intervals.")


if __name__ == "__main__":
    main()
