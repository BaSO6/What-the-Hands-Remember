# DEV-3.1 离线复现与待验证程序

先读 E2_E3_Report_ZH.md。E3_Rank.png 与报告同目录。已有测量只涉及原始 40 个开发世界。无需联网、重新仿真或模型权重即可重训已报告的 CPU 对照。

## 重现已有结果

在解压根目录执行，使用已安装 requirements.txt 中依赖的 Python 3.10 环境。绘图需要 STHeiti、Noto Sans CJK 或文泉驿正黑之一。不要使用 Python 优化模式，代码使用断言核验数据。

```bash
shasum -a 256 -c CHECKSUMS.sha256
python3 src/verify.py
DEV_PYTHON=python3 bash run_cpu.sh ../cpu_run_new
```

主输入为 input/inputs.npz、RGB_gram.npy 和 WORLD_MATRIX.json。附有 320 行输入哈希。无需传输完整轨迹。若具备 E1 原始归档，可在单独的工作副本中重建 Gram 矩阵及无标签配对。

```bash
python3 src/frames.py "$E1_RAW" ../rgb_frames
python3 src/prepare.py ../rgb_frames
```

results 下各子目录都提供 metrics.csv、by_seed.csv、averages.csv、worlds.csv 和 predictions.npz。按 scope、menu、seed、模型、秩和 world 对齐。all 为全部世界，no02 从训练和评价移除任务 02。full 允许全部动作，z 只比较 NOOP 与 Z_NEG。ensemble 先平均分数再决策，不进入三种子平均。留出任务的一次预测覆盖四个世界。一个世界的候选始终在同一折。

- history 为 M1–M4，pairs.csv 保存全部 60 对及选中标记。加权 BCE 的输出是未校准分数。
- projection 为 D 头的预测效用，NOOP 固定为零。Conditional 为普通历史条件投影。EncoderShared 是共享权重条件偏置版，Encoder 为双矩阵版。Full 只训练一次，秩标记为 24。
- ablation 为独立全秩 D 头。transfer 为后加的原 GRU 验证。随机条件逐世界分数保存在 predictions.npz，各随机组的指标在 metrics.csv，未将这部分重复展开到 worlds.csv。预测数组首维顺序为 WORLD_MATRIX.json 的世界顺序。no02 对被移除位置保留 NaN。rank4_switches.csv 为同世界同种子动作切换。energy_mean.csv 为先按折计算能量比再取均值。
- src/verify.py 从保存的分数和原始候选终局重算指标。protocol/design.md 保存开发设计。protocol/engineering 包含环境、备选视觉失败记录和旧轨迹程序检查。没有新 GPU 终局。封存数据和原始轨迹未随包分发。

## 未在 GPU 上执行的部分

remote/frozen 内为上轮冻结文件，部署权重和清单有独立哈希检查。下列命令分别用于原 E1 开发环境，E1_RAW 指包含 E1_FREEZE.json、原始代码和 runs 的目录。新输出路径应事先不存在，须位于独立 DEV 目录。run_gpu.sh 默认调用原模型环境，DEV_PYTHON 可以指定等效解释器。不会自动安装或下载权重。

```bash
bash remote/run_gpu.sh audit "$E1_RAW"
python3 remote/trace_test.py "$E1_RAW"
bash remote/run_gpu.sh replay "$E1_RAW" "$NEW_DEV/replay40"
bash remote/run_gpu.sh closed "$E1_RAW" "$NEW_DEV/fresh40"
```

前两项可在具备原始轨迹的 CPU 上完成，已通过。后两项分别为 320 对离线重放和首 40 个新初态闭环，不能把预检当成通过。若需在新初态的重复原策略路径同时采集最后八次调用，将 closed 替换为 closed_tap，两者只选一个。闭环程序共享相同命令路径，输出配对方法表。各项旧权重不可通过新结果重拟合。新初态发生重复、前缀不一致或非干扰检查失败将停止并保留已写记录。

有完整 replay40/receipt.json 之后，使用 CPU 复现环境执行下列尚未实测的内部表示比较。

```bash
python3 src/internal.py "$NEW_DEV/replay40" "$NEW_DEV/reader_replay40"
```

程序核对 640 次调用的回执、输入时间和特征哈希。M1–M6 使用同一当前帧的 16 个预训练视觉主成分和状态动作。过去七帧中 M2 的后 8 个视觉成分在 M5/M6 分别替换为相同维数的隐藏状态或 K/V 主成分，其余 8 个视觉成分共享。该设计对齐了预算，也会损失部分历史视觉信息。输出标记为独立调用的重放特征，不能更改原生验收状态。M2/M5/M6 再分别冻结并跑投影和独立删除。真实执行仍需来源、数值与终局非干扰复核。任何旧帧重放均不冒充新世界实验。本包未实现第二协议或受控物理配对。
