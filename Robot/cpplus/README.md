# CP-KVM++ 开发复现

报告和主表都在根目录。inputs 提供重建本轮结果所需的折外预测、冻结的普通历史表示、世界终局与输入。models 包含本轮参数、折定义、训练参考及补充模型。历史 E1 摄像头原轨迹、旧 E2 训练包和上一轮读出器训练包保留在原位置，文件哈希见 inputs/sources.json，未在 ZIP 中重复包含。没有原生 K/V 或新增闭环轨迹。旧部署文件另存在 gpu/frozen。

## CPU

在解压目录中用带 requirements.txt 所列依赖的 Python 3.10 执行。完整运行创建新目录，保留存档。绘图使用 macOS 华文黑体或 Noto Sans CJK，计算不依赖字体。不要用 Python 优化模式关闭断言。

```bash
shasum -a 256 -c SHA256SUMS
DEV_PYTHON=python3 bash run_cpu.sh ../cpplus_rerun
cmp results/A1.csv ../cpplus_rerun/results/A1.csv
cmp results/A2.csv ../cpplus_rerun/results/A2.csv
cmp results/A3.csv ../cpplus_rerun/results/A3.csv
```

不同 CPU 或数学库的微小浮点差异可能影响逐字节比较。code/numerical.py 用独立计算核验增量估计。code/verify.py 从同一输入、已保存的基和权重核验预测。protocol/intake.py 是当时的本地资产核验脚本，只供已有相同原目录结构的归档审计，不属于 CPU 重跑流程。

- PER_WORLD_PREDICTIONS.csv 以 scope、method、seed、world 为键。all 为全量，no02 为去 02 重训。seed=0 指确定性模型，9999 指三种子先平均分数再决策。deterministic_copy 指对齐种子的同一个确定性结果。world 为原始名最后六位。Y0 为原终局，Yb 为所列参考终局。dY 和 dU 相对该行参考计算。方向列是各模型原始分数，gate_ 和 rank_ 分别为门控和排序分数。参考动作行的零向量仅作占位。增量模型相对参考评分，是否新增由 results/A2_admission.csv 中的门槛决定。加权 BCE 和方向分数都不应直接解释为概率。policy_calls 和 physical_steps 为所选旧分支的原始成本。
- ALL_METHOD_COMPARISON.csv 给出逐种子结果。results/SEED_MEANS.csv 不含集成。results/BY_TASK.csv 给出逐任务结果。R、H、U 始终相对 NOOP，regret 为完整候选菜单总遗憾。仅 −Z 策略也以完整菜单作统一遗憾参考。方向排序指标按全部可辨候选对微平均。GATE_RANKING_DECOMPOSITION.csv 的 declared、fixed_gate、capacity 三组比较独立使用，不能混加。无变化类别缺行表示零次。
- A1 的 A00、A01、A10、A11 前位为是否使用条件门控，后位为是否使用条件排序。A2 的 rank、full、uncal 分别为只换向、含校准准入、零阈值。A3 的 GlobalCond 以前者做门控、后者做排序，Dual 为双条件。A4 的 S/W/D/J 对应普通 BCE、加权 BCE、直接效用、配对联合似然。results/A4_probabilities.csv 含 p0、条件 r/h、联合救援误伤 R/H 和候选成功概率 pe，这里 R/H 为概率。
- models/splits.json 用原始数组零基索引，excluded 是排除的任务编号字符串，须保留前导零。模型参数按折、种子、方法、秩和模块名组织。原始 Jacobian 和主角数组在 A3_*.npz。results/geometry.csv 和 gamma.csv 提供所有折值。protocol 保存设计和错误记录。
- gpu/propose.py 只读取新冻结的 BCE_increment_DEV 模型，独立于旧 G1 计划。传入 models 目录初始化 Increment，score 参数为任务号、时刻、当前九维本体和七维名义动作。未在新初态检验。

## GPU 路径尚未执行

下列命令仅适用于获授权、匹配 E1 版本与权重的独立 DEV 环境。E1_RAW 指 E1 原始归档中同时含有 E1_FREEZE.json、e0.py 和 runs 的目录。NEW_DEV 为另一可写开发目录。程序不覆盖已有输出，不下载权重。原环境依赖见 inputs/E1_environment.json。不要把 CPU 依赖装入原冻结的仿真环境。

```bash
bash gpu/run_gpu.sh audit "$E1_RAW"
python3 gpu/trace_test.py "$E1_RAW"
python3 gpu/test_native.py
python3 gpu/reader.py
bash gpu/run_gpu.sh replay "$E1_RAW" "$NEW_DEV/replay"
bash gpu/run_gpu.sh closed "$E1_RAW" "$NEW_DEV/fresh"
```

前两条为旧日志程序核验。后两项 Python 文件的独立运行仅作合成接口测试。replay 使用 gpu/native.py 的严格审核路径，保留真实掩码或空值标记。老版 vla_replay.py 仅复用其预检和环境加载等函数。若要在重复原策略的路径上记录新初态张量，选择 closed_tap 取代 closed，不要重复运行。该选项只验证终局非干扰，仍需独立的张量重复性验证。gpu/reader.py 提供重放数据校验入口和候选查询原型，未经真实模型验证。受控第二协议、自然与富集队列扩展、原生 K/V 消融、完整公开基线与实机研究尚未开展。
