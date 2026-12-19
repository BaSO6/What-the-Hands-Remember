# DEV-3.1 E2 离线复现

先看 E2_Report_ZH.md。正式开发汇总为 result/，修订前 GRU 为 legacy/result/。本包包含计算模型所需的精简输入、世界标签、参数、划分与预测。原始像素、360 条长轨迹和 OpenVLA 权重未重复打包。只使用 E1_COMPLETE40_20261212.zip 中的 DEV 记录，封存数据不参与任何脚本。

## 文件索引

- WORLD_MATRIX.json 与 SUMMARY.json 是从原始日志复算并与交付文件核对的 E1 数据。E1_input_SHA256SUMS.txt 是输入归档的逐文件校验表，e1_hashcheck.log 是本次检查结果。E1_FREEZE.json 与 E1_preflight.json 给出原始配置与环境来源。
- panel/inputs.npz 仅含前缀输入。world 和 seed 只用于分组、对齐。input_hashes.jsonl 对应 320 次调用，extraction.json 给出 token 查表缺项与成本。图像只保留分块均值和原图哈希。
- v1b/splits.json 保存 95 个外折。models.npz 含各折拟合参数，预处理用精简输入按该折重建。fit.json 给出每头参数量、优化记录和各类独立来源数。v1b/oof.npz 为确定性模型的折外分数。
- gru/models.npz 是原始 GRU 参数。gru/oof.npz 含未见任务处理修订前的 GRU 预测。v3/oof.npz 是最终 GRU 预测，v3/controls.npz 是感知输入消融参数。legacy/ 仅为历史追溯，原始脚本当时在包根目录运行。它们不属于主复现流程。
- follow/ 保存收缩基线、内部训练的模型、分数、候选比较与每个外折的最终选择。selected.csv 的成功和效用列是内层结果。外层读 result/metrics.csv 中的 Nested 行。
- result/worlds.csv 一行一个方法在一个留出世界的实际选择与配对终局。result/probabilities.csv 一行一个特征组、一个世界和一个候选的分数。连接键为 scope、split、world、feature 和 candidate。方法名通常为「特征组_目标_菜单」。W 为加权分数。D、J、Jind 和 Nested 为分值或选择余量。空项为该模型没有对应预测头。P00、P01、P10、P11 按原生结果在前、候选结果在后的顺序记录。NOOP 的 r、h 定义为零。GRU 只训练 W。
- result/focus.csv 把常用模型列到同一行。result/tasks.csv 单列逐任务表现。result/transitions.csv 分解方法相对 reference 的新增、取消、换向、同动作贡献。dS、dU 是次数和效用的差值总和。metrics.csv 的成本是对应 E1 路径长度和策略计时的和，d_ 表示相对 NOOP 的差。goal 按每个子表的绝对计数机械计算，仅在预定全样本上作开发判断。
- result/calibration.csv 包含概率预测的 Brier 和对数损失。lambda.csv 对同一 J 模型改变误伤代价，U 始终按 2 记，actual_objective 使用该行代价。action_shuffle.csv 保留每个任务的动作多重集并精确置换世界。hindsight_menu.csv 与 diagnostics.json 只用于事后描述。
- scope=all 使用完整 40 个世界，no02 表示训练与测试均删除任务 02。split=world 是逐个初态留一，task 是整任务留一。z 限于 NOOP 与 −Z，full 允许全部方向，trainDir 的单方向仅用该训练折挑选。Nested 的 full 后缀仅表示最终动作已编码在七列向量，所用菜单详见 selected.csv。risk 对 p0<0.5 出手。cross 固定门控后交叉排序。GRU1 与 GRU8 为单步和 8 步。OnlyID、IDClock 为同容量消融模型。mean 逐列平均三种子 W。Pool4 是 4 主成分收缩 J。
- frozen/ 是面向新开发世界的部署参数、初态清单、CPU 延迟和前缀干跑回执。deploy.npz 用满 40 个世界拟合，不可用它回测本批成绩。frozen/plan.json 为后续计划，尚未在新世界计分。replay_local/ 给出本机不能执行原生重放的原因。

## CPU 复现

本次用 Python 3.10.20、NumPy 2.2.6、SciPy 1.15.3、PyTorch 2.12.0 CPU。复现旧结果时保留原包。以下命令只在新建工作副本运行，第一段复制必要输入，避免覆盖。脚本使用断言校验，请勿用 Python 优化模式。不要从历史输出目录导入数据。

```bash
mkdir repro
cp *.py WORLD_MATRIX.json SUMMARY.json repro/
cp -R panel repro/
cd repro
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 core.py v1b
python3 gru.py gru
python3 follow.py follow
python3 unseen.py v3
python3 evaluate.py result
python3 permutation.py
python3 verify.py
python3 freeze.py frozen
python3 score.py frozen
```

原始前缀复算另需本次的完整 E1 归档。下列 RAW 指解压后的 raw 目录。新输出路径须未使用。结果校验以权重和分数为准，压缩文件的版本时间戳、计时和跨平台浮点尾数可能变化。

```bash
python3 e1_final_audit.py "$RAW" audit_new
python3 extract.py "$RAW" panel_new
python3 fresh.py dry "$RAW"
```

## 需要匹配环境的部分

vla_replay.py 的接口为 RAW 和新输出目录。它先核验 E1 冻结代码、公开资产 SHA、CUDA BF16 及依赖。设计为对最近 8 次调用的每一帧分别运行特征记录关闭和开启两条路径，共计划 640 次预测。输入哈希、动作 token、原始和后处理动作须完全相同。拟采集最后归一化隐藏表示及最后一层返回缓存中 7 个解码决策位置的 K/V，分别存为 replay_k 和 replay_v。该方法只形成重放特征，即使逐帧一致也不自动授予原生 KV 身份。需要实际完成插桩全轨迹与终局非干扰检查后，才能另行评估原生读出。此次只实际执行到来源预检。

fresh.py 的 run 模式接收 RAW、新输出路径、一个块号。它复用原环境与生成器，新建 20 个同套件的开发初态，在动作落地前保存冻结预测和摘要，然后才对这些新世界逐分支核验。块号 1 和 2 合成首个复现面板。没有自动启动脚本，没有已执行的新轨迹。今后批次应核对跨块物理初态哈希和每个分支的完整性，先通过小规模环境验证再作正式统计。GPU 路径未在本机验证。
