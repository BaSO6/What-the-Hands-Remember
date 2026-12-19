# What the Hands Remember

后到指令下的机器人失败记忆与一次纠正。研究问题是在未来请求尚未揭示时，如何在有限字节内保留会改变后续物理纠正动作的历史证据。

## 当前研究路线

- [语言主线与现有语料的成对核验](Robot/outputs/Instruction_Audit/paired/README_ZH.md) — 同一目标换说法能否稳定，语义变化时能否正确切换。含两模型的逐组复算和严格语义配对的缺口。
- [已知目标的一次纠正与 31 个漏救目标的逐例复核](Robot/outputs/Recovery_Transfer/README_ZH.md) — 物理预实验。首轮 7,200 个请求显示动作与响应对齐的价值，尚未证明 Witness 和归因稳定超过普通候选回归。新增研究另行归档，未纳入早期发布时的静态文件清单。

- [研究路线与证据（中文研究文档）](Robot/outputs/What_the_Hands_Remember_研究路线与证据.docx)
- [已知目标的一次纠正 P0](Robot/outputs/Recovery_Witness_P0/README_ZH.md) — 三杯仿真、真实动力学分支、状态和 RGB 消融、未知未来请求。冻结门槛未通过。
- [Branch B 盲读记忆与回位](Robot/outputs/BranchB/README_ZH.md) — DROID 人写描述、视觉历史和姿态绑定、强基线、交互结果及动力学审计。
- [Instruction Audit](Robot/outputs/Instruction_Audit/README_ZH.md) — 后到指令与逐例分析。
- [Blind Recovery](Robot/outputs/Blind_Recovery/README_ZH.md) — 封存后揭示目标、三杯纠正动作与镜像反例。
- [Hands Mechanism](Robot/outputs/Hands_Mechanism/README_ZH.md) — 双杯写入、读取及历史干预。
- [Active Recall](Robot/outputs/Active_Recall/README_ZH.md) — 付费观测、决策规则与预算上界。
- [Visual Witness](Robot/outputs/Visual_Witness/README_ZH.md) — 持续工作流、主动观测与外部视觉对照。
- [Instruction Memory](Robot/outputs/Instruction_Memory/README_ZH.md) — 技术路线、开发记录、22 项旧证据及其原始路径。
- [Delayed Instruction](Robot/outputs/Delayed_Instruction/README_ZH.md)、[Recovery Decisions](Robot/outputs/Recovery_Decisions/README_ZH.md)、[MOSAIC Audit](Robot/outputs/MOSAIC_Audit/README_ZH.md) — 离线复算、反事实分支和旧档案审计。

现有证据包含仿真物理终局、真机录像检索后的仿真回位以及离线复算。两模型尚未在同预算条件下达到相对于全部强基线的预定提升门槛。真实失败录像、有限记忆、后到自然语言以及原任务物理终局的联合验收仍待完成。

## 早期实验与证据来源

目录保留两个原项目的相对布局，便于旧脚本定位路径。

- [`具身/`](具身/) — 对象与时间绑定的早期 Toy、严格配对动态失败实验、机器人耦合实验、GCT 分叉及反馈重放归档，以及原研究方案。
- [`Robot/`](Robot/) — 当前完整实验系列及其所用的早期 KV、物理分支、选择器、动作几何和迁移实验；旧证据索引见 [22 项证据](Robot/outputs/Instruction_Memory/evidence/README_ZH.md)。

## 数据与复现

代码、协议、主要逐例结果和小规模数组可直接在仓库查看。大容量轨迹、图像、数组及原始旧归档通过 [数据 Release](https://github.com/BaSO6/What-the-Hands-Remember/releases/tag/research-data-20261219) 按来源分包保存。

- `FILE_MANIFEST.csv` 列出每个归档文件的相对路径、字节数、SHA-256 及存储位置。
- `DATA_ASSETS.json` 列出下载包和 SHA-256。
- `restore_data.py` 可用 GitHub CLI 下载并校验数据，恢复原始目录布局，并恢复字节完全相同的重复记录。

```sh
git clone https://github.com/BaSO6/What-the-Hands-Remember.git
cd What-the-Hands-Remember
python3 restore_data.py
```

各实验的 README、协议、REPRODUCE 与校验程序给出复算条件。模型权重、第三方原始数据集及完整云端环境应按对应实验说明取得。Flickr8k 的原始照片保留来源索引、描述、下载/生成脚本及实验结果；需按原数据来源获得图片。完整文件路径见 `EXTERNAL_FLICKR_FILES.txt`。

本仓库汇集截至 2026-12-19 的本地已运行实验，各实验原始报告中的阶段、基线、统计单位和限制仍适用。
