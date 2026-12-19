# 实际运行结果审计

生成时间：2026-11-08T12:12:07.427420+00:00。华为云现有实例；付费 API 调用 0。

这是开发实验记录，不是已经证实的新方法。最终确认任务 8–9 尚未启用。

| 运行 | 已完成轨迹 | 成功 | 运行异常 | 状态 |
|---|---:|---:|---:|---|
| dev_baseline_more_v1 | 4 | 4 | 0 | completed_acquisition |
| dev_baseline_v1 | 2 | 1 | 0 | completed_acquisition |
| dev_signal_random_more_v1 | 4 | 3 | 0 | completed_acquisition |
| dev_signal_random_v1 | 2 | 2 | 0 | completed_acquisition |
| dev_signal_remove_more_v1 | 4 | 3 | 0 | completed_acquisition |
| dev_signal_remove_v1 | 2 | 2 | 0 | completed_acquisition |
| dev_transfer_hidden_v1 | 6 | 6 | 0 | completed_acquisition |
| dev_transfer_probabilities_hidden_v1 | 6 | 5 | 0 | completed_acquisition |
| dev_transfer_probabilities_v1 | 6 | 6 | 0 | completed_acquisition |
| dev_transfer_sequence_v1 | 6 | 5 | 0 | completed_acquisition |
| dev_transfer_teacher_v1 | 6 | 5 | 0 | completed_acquisition |
| discovery_tasks2to5_v1 | 12 | 9 | 0 | completed_acquisition |
| pilot_gpu0_v1 | 3 | 2 | 0 | completed_acquisition |
| pilot_gpu1_v1 | 3 | 3 | 0 | completed_acquisition |

## 相同初态下的开发对照

| 方法 | 配对数 | 失败变成功 | 成功变失败 | 双侧配对 p（探索性） |
|---|---:|---:|---:|---:|
| remove | 6 | 1 | 1 | 1.0000 |
| random | 6 | 1 | 1 | 1.0000 |
| teacher | 6 | 0 | 0 | 1.0000 |
| sequence | 6 | 1 | 1 | 1.0000 |
| probabilities | 6 | 1 | 0 | 1.0000 |
| hidden | 6 | 1 | 0 | 1.0000 |
| probabilities_hidden | 6 | 1 | 1 | 1.0000 |

随机对照若同样改善，不能把改善归因于候选信号。内部对齐指标改善，也不能代替实际成功率。
配对初态的图像和物理状态一致性见 RESULTS_AUDIT.json。样本少、多项探索，不能用这些 p 值选择性宣称有效。

## 实验覆盖与尚未完成的部分

| 实验 | 已有实际证据 | 仍需完成 |
|---|---|---|
| E00 | 官方模型、解码一致性、状态恢复、训练/开发轨迹 | 更大复现样本 |
| E01 | 任务×物理扰动的固定前缀对数比 | 更多任务/物理参数、同义指令对照 |
| E02 | 内容/路由/交互重构及下游分量替换 | 多状态稳定性、可部署指标 |
| E03 | 6 个层位特征、同容量读出、按任务交叉验证 | 多骨干与罕见失败样本 |
| E04 | 精确 KL、局部 Fisher、多扰动幅度、光照和零变化对照 | 更多物理方向 |
| E05 | 原始动作、解码后命令、执行器与物理状态 | 更细的限幅/控制器机制分析 |
| E06 | 固定信号方向、等强度随机方向、真实配对执行 | 稳定超过随机对照、冻结独立确认 |
| E07 | 9 条同状态物理动作分支、离线 oracle 风险重加权 | 可部署风险模型及在线重加权验证 |
| E08 | 两轮不同经验来源、4 种格式、同起点适配器、实际控制评估 | 响应算子、输入记忆注入、32/128/512 KiB 预算对照 |
| E09 | 经验分布实测、三种筛选的同更新量参数对照 | 策略生成新数据的完整多轮闭环 |
| E10 | 参数更新前后的对数比/熵/隐量及一阶预测 | 跨种子稳定性和更大更新范围 |
| E11 | 隐向量事件分类与经验转移图 | 物理解释及独立验证；图不是因果结论 |

## 数据与可复核性

模型为 OpenVLA 7B LIBERO-Spatial；环境为 LIBERO + robosuite + MuJoCo。演示为官方人类遥操作的仿真数据，不是实机录制。
模型大文件和 10 个演示文件均与仓库固定版本公布的 LFS 哈希一致；源码文件与固定 Git 提交逐项一致。
历史运行保存配置、代码哈希、轨迹、视频和错误；较晚加入完整源码快照，早期运行不能仅凭当前源码逐字还原。
测试集保持未使用；任何后续优化先在开发划分完成。
