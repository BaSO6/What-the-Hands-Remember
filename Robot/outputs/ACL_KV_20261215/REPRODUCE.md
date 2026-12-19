# 数据与复算

## 本地复算

在解压后的目录中运行下列命令。分析只需 Python 3.10 或以上版本与 NumPy。默认离线执行。包内的 CSV 是本次快照，运行时会刷新快照时间。

```bash
shasum -a 256 -c SHA256SUMS
python3 -m pip install numpy
PYTHON=$(command -v python3) bash run_analysis.sh
python3 report.py REPORT_ZH.md
python3 dashboard.py explorer.html
```

run_analysis.sh 依次验证原始事件分布、生成逐状态排序和选择表、聚合分配结果、核验闭环配对、检查协议摘要，并从相同任务的重采样计算区间。支持 NumPy 2。不要把并发运行的部分批次补成失败。results/paired_success.csv 只含四路配对，六路结果见 results/six_arm_success.csv，首次六路配齐后才会出现。

## 目录

- data/scenes 为无损保存的 400 个开发状态和图像。panel 为 OpenVLA 原生前缀、四路概率、缓存开销、梯度和误差内积。motion 为动作在五个时刻对应的物理回放。reset 恢复见 recover.py 和 check_render.py。
- data/cross 与 data/crosspub 分别给出跨架构受控探测和公开算子探测。VLA-0 的第一次实验用 cross_initial.py，SpatialVLA 用固定缓存的 cross.py。后追加实验用 crosslib.py 和 cross_pub.py 或 cross_pub2.py。VLA-0 的公开子集还在四个任务上核对了 KIVI 原结果。
- data/trial、refine、v2dev、v3dev 是调参记录。ablate 和 separate 是校准干预。held、public、transfer、v3transfer、budgets 是开发验证。文件中 10 表示 LIBERO-Long。状态名由套件、任务编号、任务内索引构成。F、R、C、N 的顺序固定。
- data/batch_dev、adaptive_dev 为闭环批次，每五个起点一组。决策来自 data/decisions，只在初始状态和第一帧一致时关联。各组秒数覆盖活动 batch，已完成的样本保留占位。
- zenith 包括公开内核抽查、分配搜索、单层敏感度和独占三层计时。mixed_v2.json 含固定计划。联合与对角标签分别为 columnfusion8x3 和 columnDiagonal8x3。前缀 2column 表示自适应编码中给文本额外保留至多两位。9column 表示原始静态复查。
- data/weights.sha 冻结六个检查点的配置与权重摘要。模型权重、共享库和第三方源码仓库未打包。原始服务器的工作目录、配置和依赖路径保留在脚本里。若跨机器重跑 GPU 部分，需先按当地模型位置调整路径，不能直接使用这些绝对路径。

## 服务器与算子来源

华为云使用两张 A100，OpenVLA 环境为 torch 2.2.0+cu121、transformers 4.40.1、robosuite 1.4.0，仿真后端为 OSMesa。VLA-0 和 SpatialVLA 分别隔离使用 transformers 4.51.3 和 4.47.1。Zenith 使用 A100，torch 2.4.1+cu121。

| 上游仓库 | 提交 |
|---|---|
| [OpenVLA](https://github.com/openvla/openvla) | c8f03f48af692657d3060c19588038c7220e9af9 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | 8f1084e3132a39270c3a13ebe37270a43ece2a01 |
| [VLA-0](https://github.com/NVlabs/vla0) | b78db19eda67b02844fe82b8929e1f94de7f2dcc |
| [KIVI](https://github.com/jy-yuan/KIVI) | 876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6 |
| [KVQuant](https://github.com/SqueezeAILab/KVQuant) | 57a238357f0ffe50084670fcd5781c9848f80ea2 |
| [KVTuner](https://github.com/cmd2001/KVTuner) | 96dd05eb2fe350c72c1a3dfdca04e878506f7c17 |

## 新建 GPU 试验时的依赖顺序

1. original 中的 e0.py 和配置对应 env.sh 中的外部 Python 模块路径。上游算子目录应与 pub.py 和 verify_public.py 引用位置一致。先运行 scenes.sh，再运行 panel.sh 和 motion2.sh。所有模型构建都使用各自共享权重。
2. 在构建校准计划前先用 ablate.py 和 separate.py 采集干预。fit_plan.py、search.py 和 robust_search.py 仅用 Spatial 索引 0、1。后两项在 Zenith 的 data 目录运行，PYTHONPATH 指向上一层。计划的原始快照可直接读取。
3. run_transfer.sh、run_budget.sh、adaptive_queue.sh 和 public_eval.py 复核固定前缀。原有目录按文件存在性续跑。请在新位置做独立复现，防止混入快照。
4. 在已有服务器上，bash run_analysis.sh --sync 从 SSH 别名 huawei-current 同步小文件后复算。原始队列是本地 nohup 进程，不是定时服务，实例停机后不会自动重启。dev_queue.sh 与 queue_adaptive.sh 的 A、B 两路分别使用不同的锁。仅显存不足时 watch_memory.sh 允许有限重试。协议校验或初态配对不通过时应保留错误。

## 闭环后处理

- 华为云任务目录为 `/home/ma-user/modelarts/user-job-dir/acl_kv_20261215`。live/progress.json 是原四路，live/six_arm_progress.json 单列两个自适应方案。两者由作业内的进程定期刷新，可能相差一至两分钟。analysis/DEV_COMPLETE 仅在 400 个六路起点配齐、首帧选择全部关联、复算校验通过后产生。
- 追加决胜规则与初始 20 个起点名单在 followup.py。主分析和追加规则分别见 results/paired_stats.csv 及 results/followup_summary.csv。逐状态探测与分配联合分析见 results/tradeoff.csv。
- collect_complete.sh 为这次批处理的最后一步，最多等待 48 小时。仅在远端成功标志出现后同步，重算核验通过后才更新本地实验目录。依赖本机进程、SSH 和网络连接。云端分析不依赖本机保持在线。
