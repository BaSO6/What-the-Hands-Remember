# 主张与证据边界

| 主张 | 数据与复核位置 | 当前判断 |
|---|---|---|
| 旧 OpenVLA 历史候选的世界间方差占比 94.94% | CD_KVM_CONDITIONAL_DISTRIBUTION_REPORT.md 的折中位数，范围 94.32%–95.91%。原件摘要哈希见 inputs/sources.json | 旧 48 世界的历史读出诊断。主成分可能忽略候选差异，不能由此推出低方差信息必定有用 |
| 旧几何检验能预测改进 | inputs/old_distances.csv 的 1,024 行中 204 个有效检验，最小原始 p=0.08333，最小全局 BH q=1 | 未见可靠预测关系。部分任务折很少 |
| 既有 E1 有可救空间 | inputs/WORLD_MATRIX.json，inputs/costs.json，历史 360 轨迹 | 26/40 至事后 34/40，8 个失败可救，六个固定方向 U 全负 |
| 固定 −Z 加拒绝器有效 | ALL_METHOD_COMPARISON.csv 中 B.GRU1.z 和 B.GRU8.z | 主种子均 32/40。八步各种子 32、31、26。去 02 重训主种子 26/36。仅开发 |
| 换方向收益 +5 是稳定的排序优势 | results/A1_main.csv、results/contrasts.csv、results/paired_bootstrap.csv | 固定全局门控确实 +5，条件门控也 +5，BCE 为 0，联合全菜单为 −1。依赖门控与种子 |
| 新增干预抵消收益 | GATE_RANKING_DECOMPOSITION.csv 中 A1.r4.A11 对 A00 | 开始 −6、取消 +1、换向 +5。新增误伤集中在 1729 |
| 增量优化比参考策略成功更多 | A2.Current.BCEz.full 对 A2.ref.BCEz | 成功数相同，少救和少伤各一，U 多 1。去 02 重训效用为负 |
| 两个低秩空间必须解耦 | SUBSPACE_ANALYSIS.json、results/geometry.csv、results/tied_operator.csv | 未支持。交换空间后重训没有明显效用损失，同一效用算子的排序导数完全位于其行空间内 |
| Γ 能预测成功率 | results/gamma.csv 及 A3 的条件与全局对照 | 秩 4 的归一化差较大，条件和全局平均效用相同。尚无独立预测验证 |
| 历史对最优决策必要 | inputs/pairs.csv | 20 对观测近邻均有共同最优动作，无完全相同输入。60 对中唯一最优集无交集者观测不同 |
| 删除 K/V 方向可破坏决策 | MECHANISM_INTERVENTION_RESULTS.json | 未运行。旧普通历史外部删除出现反向结果。恢复原分量只说明可逆 |
| 新世界有效、跨协议有效、KV 更省样本或超过公开系统 | CLOSED_LOOP_RESULTS.json、KV_IDENTITY_AUDIT.json | 尚未检验。无新闭环，无真实 KV 对照，无第二协议或第二骨干结果 |

旧项目冻结和旧 π0.5 动作非干扰问题均未变更。理论文稿中的有界构造和高斯替代量只用于提出假说。它们不计作机器人实验。
