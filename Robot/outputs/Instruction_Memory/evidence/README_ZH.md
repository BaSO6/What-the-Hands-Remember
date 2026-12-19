# 指令、记忆与机器人行为的证据索引

建议先读 E02 的严格配对、E19 的延迟写入和 E15 的物理终局。三者各自检验一项条件，尚未在同一批自然语言任务中同时满足。新物理实验及静态移植双差另见同级目录，均未重复收录。

表格链接指向包内摘录。[完整索引](index.csv) 按条目列出原始相对路径和包内路径。[逐文件校验](files.csv) 记录对应关系、字节数与 SHA-256。原路径以 Robot 为根，../具身 指其同级目录。复算表保留其实际出自的分析目录。

六组中的样本有复用，不宜相加。救回指继续失败且干预成功，误伤指继续成功且干预失败。选择上限使用已知终局。数据均为既有实验，未新增仿真或训练。

## 1　对象与时序

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E01 事件归属与误报** <br>[summary.csv](E01/summary.csv) · [paired_bootstrap.csv](E01/paired_bootstrap.csv) · [experiment.py](E01/experiment.py) | 3 种子，每种同分布及噪声变化测试各 2,000 条 | 同为 192 B，绑定与无绑定的 AUPRC 为 0.857 和 0.737。噪声改变后绑定模型误报率达 27.4%。 | 目标从首步给出，读出另有当前信号。 | 绑定消融和分布变化对照。 |
| **E02 严格配对的顺序与绑定** <br>[summary.csv](E02/summary.csv) · [information_loss_bounds.csv](E02/information_loss_bounds.csv) · [paired_bootstrap.csv](E02/paired_bootstrap.csv) · [learning_curve_all_seeds.csv](E02/learning_curve_all_seeds.csv) · [experiment.py](E02/experiment.py) | 3 种子，每种顺序与绑定各 800 对 | 丢失指定关系后准确率均 50%。路径滤波器依次为 92.8%、92.5%，GRU 为 73.3%、71.6%。 | 人为配平，滤波器预知拓扑。目标是编号。 | 验证只改关系时观测相同、动作价值不同。 |
## 2　提示改变与选择

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E03 只换左右一词** <br>[SUMMARY.json](E03/SUMMARY.json) · [test_pair.py](E03/test_pair.py) · [folder_check.json](E03/folder_check.json) | 3 对初态，每条执行 220 步 | 命令不同 219、220、220 步，六条均未连续十步满足侧放代理。初态 2 的固定候选交互量从 BF16 的 +31.25 变为 FP32 的 −4.12 每米。 | 第零步给目标。侧放代理未经专家验证。 | 按新目标验收成功谓词。分开记录动作和完成率。 |
| **E04 固定前缀换指令并移动碗** <br>[results.jsonl](E04/results.jsonl) · [diagnose.py](E04/diagnose.py) | 同一第 40 步状态，5 档位移 | 首词元固定候选 236、239 的中心差分仅在 0.25 mm 时跨指令反号，0.5、1、2、5 mm 均未反号。 | 替代指令改动多处，只有单例。新指令的正负端 logits 未完整归档。 | 在多个扰动尺度复核方向。 |
| **E05 单来源跨任务迁移** <br>[SUMMARY.json](E05/SUMMARY.json) | 24 项任务，96 次配对初态核验 | 单提示基线 3/24，单提示 RL 为 4/24，SFT 为 2/24。预设的物理分支 0/6 完成。 | 每任务仅一个初态，训练模型变动。 | 复用配对检查，未执行项单列。 |
| **E06 同图换抓取目标** <br>[target.csv](E06/target.csv) · [pairs.csv](E06/pairs.csv) · [pairs.json](E06/pairs.json) | 64 个初态，两指令，两组噪声方向 | 全层各自前缀下 9/64 反转，4 个偏向指定物。分方向都重现且方向一致仅 1 个，方向与预期相反。 | 视觉图块有全图上下文。加噪不等于删除。 | 先区分提示敏感性和位置偏好的反转。 |
| **E07 同预算交换与条件排序** <br>[squares.csv](E07/squares.csv) · [audit.json](E07/audit.json) · [summary.json](E07/summary.json) | 与 E06 共用 64 对场景，128 帧，1,536 个四格 | 至少一轴反转 200 格，分半复现 107 格。预测和实测同向反转仅 26/215 条实测反转轴。 | 此处改 K/V 位宽，固定指令。轴和格的分母不同。 | 分别报告反转频率、预测命中和留出选择代价。 |
| **E08 同指令跨初态打乱** <br>[quant.csv](E08/quant.csv) · [quant.json](E08/quant.json) | 与 E06 共用 64 对场景，128 帧 | 相对组内置换，当前状态分数的整包 KL 低 40.25%，56/64 对改善。 | 末层离线排序。简单优先分配 K 仍是强对照。 | 只换分数，保持观测、处理对象与字节数不动。 |
## 3　假编辑、精度与词频

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E09 等词频交换与地标改写** <br>[matched_summary.csv](E09/matched_summary.csv) · [true_label_relations.csv](E09/true_label_relations.csv) · [context_contrasts.csv](E09/context_contrasts.csv) | 两组各 32 个来源，31 个其他目标，2 种子 | 两词均重合相对均不重合的强度比由 2.14、2.03 降至 1.04、1.19。扣背景后同类地标更敏感，真答案得分上升仅 53.35%、47.77%。 | 虚构登记表上的受限 LoRA 训练，交换也改变了邮局对照。 | 平衡指令与动作频率，核对改写和有符号效果。 |
| **E10 移除方向与等距假编辑** <br>[summaries.csv](E10/summaries.csv) · [activation_A.csv](E10/activation_A.csv) · [activation_B.csv](E10/activation_B.csv) · [activation_C.csv](E10/activation_C.csv) | 三组各 992 个有序事实对，2 种子 | 移除来源方向相对旋转无关分量，真答案响应变号率高 28.23、33.62、35.94 个百分点。 | 前两组沿用 E09。测的是适配器读出方向。 | 保持改动距离与向量长度，另设精确复制。 |
| **E11 舍入造成的非加性** <br>[factorial.csv](E11/factorial.csv) · [factorial_pairs.csv](E11/factorial_pairs.csv) | 72 个旧状态，各 16 个等字节组合 | 概率变异中加性模型未解释的比例由 FP32 后段的 5.66% 升到仅末次转 BF16 的 42.07%，原生为 61.49%。 | 仅第一组转换隔离了最后一次舍入。掩码按 FP32 设计。 | 用同掩码、同精度参照检查交互。 |
| **E12 评价路径改变排序** <br>[recount.json](E12/recount.json) · [winner_summary.csv](E12/winner_summary.csv) | GUI 两模型末层各 1,200 对，机器人另 2,000 状态 | 以 FP32 尾部为参照，居中使 GUI 反转由 207、456 降至 9、16。机器人八选一错误由 390 降至 2，改用原生参照则由 347 升至 396。 | 两个领域独立计数。排名变化无法直接换算为命中。 | 事先锁定参照路径并补原生复核。 |
## 4　分叉救伤与动作代理

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E13 Long 的方向分叉** <br>[e1_summary.json](E13/e1_summary.json) · [e1_pairs.csv](E13/e1_pairs.csv) · [e1_decisions.csv](E13/e1_decisions.csv) | 10 任务共 40 世界，继续和六个方向 | 继续 26 次成功，逐世界事后最多 34 次。固定 −Z 救 6 伤 8。 | 同一终局用于选优和评分，每个分支只观测一次。 | 先估可救空间。固定动作和继续都须比较。 |
| **E14 历史与干预时机** <br>[metrics.csv](E14/metrics.csv) · [averages.csv](E14/averages.csv) · [by_seed.csv](E14/by_seed.csv) · [worlds.csv](E14/worlds.csv) · [rank4_switches.csv](E14/rank4_switches.csv) · [GATE_RANKING_DECOMPOSITION.csv](E14/GATE_RANKING_DECOMPOSITION.csv) | 沿用 E13，整任务留出，3 种子 | 限定 −Z 时，主种子一步与八步 GRU 同为 32/40，去任务 02 后八步与继续同为 26/36。另一个七选一协议中当前观测 M1 成功率 69.17%，真实八步 M2 为 60.00%。秩 4 投影相对全局投影换向净增 3 次成功，新增干预净减 3 次。 | 三个种子的 120 次选择共享同一批世界。不要把效用 dU 当作成功数 dY。 | 比较当前、重复、乱序和错配历史，分开核算时机和选向。 |
| **E15 Spatial 的成败与分叉** <br>[gct_scores.csv](E15/gct_scores.csv) · [gct_points.csv](E15/gct_points.csv) · [gct_conflicts.csv](E15/gct_conflicts.csv) · [gct_summary.json](E15/gct_summary.json) | 120 世界，每个两时点，主取第 40 步 | 规范继续 95 次成功，25 个失败中 10 个可救，95 个成功中 23 个有被误伤风险。任务 03 有两例所需动作不相交。 | 原轨迹和规范继续在第 40 步有 13 个终局不一致。两例当前观测不同。 | 并查原路重放和重复继续。报告一致子集。 |
| **E16 第十二步进展与终局** <br>[feedback.csv](E16/feedback.csv) | 32 个分层开发世界，76 次实际编辑 | 短时进展超过 +0.5 mm 的 36 次无救回。两次救回的进展分别为 −2.81 和 −1.41 mm。 | 两次救回都来自任务 08。这里按实际编辑筛选。 | 保留代理判断有害的样本，按续控方式配对。 |
| **E17 首段一致与闭环成功** <br>[episodes.csv](E17/episodes.csv) · [rates.csv](E17/rates.csv) · [paired.csv](E17/paired.csv) · [command_agreement.csv](E17/command_agreement.csv) · [prefix.csv](E17/prefix.csv) · [endpoint_switches.csv](E17/endpoint_switches.csv) | 2,000 个初态，各四个控制器 | WF3 到 Correct3 前五步一致率由 52.70% 升至 64.30%，成功率由 75.00% 降至 74.15%。共同匹配的 926 例中 197 例成败不同。 | 差异区间跨零。共同匹配属于事后分层。 | 动作代理和终局并报。按初态配对。 |
| **E18 尾部代价与提前终止** <br>[conditions.csv](E18/conditions.csv) · [rates.csv](E18/rates.csv) · [summary.csv](E18/summary.csv) · [regret.csv](E18/regret.csv) | 另一个第 80 步面板，2,000 个状态 | 11 选 1 命中 1,959 次，按 early=96 计，191 个状态贡献 84.20% 选择损失。 | 逐状态按 early=commands 计则有 198 个，另 7 个命令数不足 96 且损失均为零。终止后固定末位置。 | 给出选择损失分布和提前结束分层。 |
## 5　延迟目标与预算

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E19 先写定长码再揭示请求** <br>[pattern_counts.csv](E19/pattern_counts.csv) · [restricted_results.csv](E19/restricted_results.csv) · [restricted_contrasts.csv](E19/restricted_contrasts.csv) · [restricted_books.json](E19/restricted_books.json) | 沿用 E02 的普通遮挡测试，共 6,000 段历史 | 样本上精确复现既有策略，目标已知、目标延迟、目标和禁令延迟分别需 2、4、6 bit。2 bit 预留禁令令成本从 0.24912 降至 0.23990，成功率从 86.52% 降至 86.10%。 | 固定策略、固定请求支持集，解码表共享。只用对象和禁令编号。 | 风险、成本和成功分列。另计共享表和读写开销。 |
| **E20 延迟禁令改变可合并性** <br>[long.json](E20/long.json) · [menu.py](E20/menu.py) · [menu.csv](E20/menu.csv) · [menu_summary.json](E20/menu_summary.json) | 沿用 E13，20 对近邻及 7 种清单 | 一对世界全开放可共用 −Z，禁用后无法共用成功动作。两清单等权损失 25 个百分点。全部组合仅从 237/280 降至 235/280。 | 事后上限。变更允许动作集合，没有实际更换语言。 | 同时给出突出案例和完整分母。 |
## 6　仅供附录的机制

| 证据与随附表 | 样本 | 读数 | 解释限度 | 建议用途 |
|---|---|---|---|---|
| **E21 路径外信息与局部代理** <br>[g10.csv](E21/g10.csv) · [y_real.csv](E21/y_real.csv) · [y_real_summary.csv](E21/y_real_summary.csv) · [logit_swaps.csv](E21/logit_swaps.csv) | G10 共 72 个状态。另一个读出诊断共 44 个状态 | G10 中贪心一致的 69 例仍有 32 例换选。另 44 例中 Y 读出误差下降 41 例，其中位置分布误差下降 14 例、上升 25 例、持平 2 例。 | 两批独立计量，G10 和 E11 复用。另附 14 个首分歧点的 logit 交换表，原生路径 44/56 轴在不同背景下变号，样本按分歧筛选。 | 拆分读出、动作概率与物理响应。 |
| **E22 物理非加性与可达性** <br>[summary.json](E22/summary.json) · [interactions.csv](E22/interactions.csv) · [commands.csv](E22/commands.csv) · [intervals.csv](E22/intervals.csv) | 31 个严格复现世界，1,302 个动作四格，另查其中一个触杯状态 | 39 格有接触非加性。单例人工重配令触杯概率高 22.19 个百分点，真实 K/V 编辑仅约 0.064 个百分点。 | 单状态的采样期望不代表闭环抓取成功率。 | 对照理论最优、可实现干预和实际执行。 |

## 如何复核

共 22 项，73 个源文件，合计 14,472,216 字节。E18 的 regret.csv 仅保留 pool=11 且 rule=var_contrast/mix 的 2,000 条记录，其他按原字节保留。E20 的 menu.py 可用本目录中的 long.json 独立重算。其他历史脚本用于核对生成规则，原运行环境和模型未打包。

在本目录运行 `python3 build.py`，用 Python 3.9 或以上版本的标准库核验随包文件并重建索引。若仍在原工作区，运行 `python3 build.py --source ../../..` 从指定的 Robot 根目录重新摘取清单中的文件。脚本只整理证据，不重新训练或估算原实验指标。
