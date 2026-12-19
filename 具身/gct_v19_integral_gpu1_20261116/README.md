# V19 失败预警与干预
- `analysis/V19_EPISODES.csv` 按轨迹合并第 40 步评分、冻结阈值报警、原始成败和配对状态。
- `data/worker1/` 保存 GPU1 正式结果及严格重放诊断。20 条基线含 3 次失败，第 40 步配对 19 个。
- `smoke/` 保存独立的环境检查。根目录 Python 文件和冻结参数用于复现。
- `reports/` 是服务器复制来的旧报告，其中计数为零。当前统计以原始 JSON 和 `analysis/` 为准。

```bash
python3 analysis/summarize.py
python3 analysis/close_event_audit.py --v19-root data/worker1
```

V16 冻结阈值的 V19 检出数分别为联合积分 1/3、最近 5 步 0/3、持续熵 2/3。持续熵 AUROC 0.765，成功轨迹误报 4/17。首次闭合前的有符号熵加权距离积分方向未复现，AUROC 0.275。冻结分数按固定第 40 步计算，首次闭合分析按每条轨迹的事件时间对齐。

拟合入口为 `analysis/fit_warning.py`，输入 V19 原始安装包中的 `historical/UNIFIED_STEPWISE.csv`。结果和参数保存在 `analysis/V16_ENTROPY_MODEL.json`。该对照在查看过 V19 初步结果后设计，属于探索性分析。
