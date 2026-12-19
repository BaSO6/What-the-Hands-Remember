GCT / V21 只读审计导出，生成时间 2026-11-19T16:37:57.095763+00:00。

主数据位置
- V21 开发基线 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_v21_final_icml_20261117/dev/baseline，120 条完整源轨迹。
- V21 开发配对 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_v21_final_icml_20261117/dev/paired，240 个 PAIR.json，全部 valid=true，960 条干预轨迹。
- 选择器 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_actionability_20261118/CHECKPOINT_SCORES.json，240 个检查点的逐候选估计、选择和实际 delta。
- 反馈实验 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_feedback_identification_20261118，当前各窗口进度见 EXPERIMENT_PROGRESS_AT_EXPORT.json。完成数可能在导出期间继续变化。
- 预警输入、模型、OOF /tmp/gct-warning-export.B9xwPAsS/gct_failure_warning_20261118，178 条兼容轨迹的数据包和完整事件定义代码。
- 风险几何 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_risk_geometry_20261118 与 /home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results/gct_actionability_20261118，包括随机等幅对照、CPU 物理探针、报警可达性和任务留出结果。
- 原始因果工程 /home/ma-user/modelarts/user-job-dir/robot/causal_e14/current。
- 可运行依赖源代码 /home/ma-user/robot_coupling_20261108，导出顶层 Python 和 requirements，不含权重和整个运行环境。

明确缺失
1. 240 个原配对的两次 canonical NOOP 完整动作/状态轨迹未保留。PAIR.json 仅有两次成功标记、步数和 noop_reproducibility 摘要。MISSING_CANONICAL_NOOP_TRACES.json 列出全部主键。不能用源基线替代 canonical NOOP。
2. 原源轨迹与 canonical NOOP 有 21 个终局不一致检查点，保留全部案例，列表在 ORIGINAL_VS_CANONICAL_NOOP_DISAGREEMENTS.json。
3. 独立 virtual probe 当前为 0/32，归档响应为 32/32。独立 OOF 尚未生成时，仅提供 archive_response_task_oof 的教师诊断。原矩阵未记录编辑后下一帧相机 SHA，独立 probe 将另行核查。
4. 新 DEV 组、可观测学生、终局响应选择器和真机验证尚未完成。此包不创建替代结果。
5. 12 步窗口尚在运行时，包含所有已稳定落盘的原始分支，未完成世界可能已有部分分支。清单记录文件快照时间；不等待任务结束。
6. 旧 NPZ 中仅剔除图像成员，逐项写入 manifest.omitted_media_members。其它数值 .npy 成员原字节保留，原 NPZ 与导出 NPZ 均有 SHA。png/pdf/视频、模型大权重、私密文件、冻结世界、缓存和备份中的冻结状态均排除。拟合的小型 sklearn 参数文件共 17 个，便于复核，未加载执行。
7. 源 NOOP 全状态原本只记 qpos/qvel/ctrl 和图像 SHA，完整 solver/controller 未全部逐步存档。新重放审计记录了可用更广状态，原缺失不能由导出恢复。

联结与字段映射
episode 是 world_id，task 是从 0 起的 task_id，init 是官方基底初态索引，cut 是 checkpoint_step。联合主键为 (episode, cut, arm, feedback, fixed_steps)。
DEV_240_CANDIDATES_AND_SELECTORS.csv 有 240×5=1200 行，包括 NOOP 与四种干预。NOOP 的估计收益是定义为零的参照，first_action 留空以体现未保存的轨迹。
noop_terminal_success 来自 PAIR.noop_success；branch_terminal_success 来自各原 branch.success。true_pair_delta 为两者之差，并核对 CHECKPOINT_SCORES.delta。
selected_by_ridge 和 selected_by_factorized_pessimistic 对应 choices 的 arm 索引，-1 为 NOOP。estimated_value 是扣除成本前的原 estimates。实际选择规则与成本 .02、最小成本后收益 .02 在 actionability.py 中。
每回合首个有效检查点 120 条，选择明细在 SELECTOR_FIRST_CHECKPOINT_120.csv。重算 Ridge 22 次、0 救援/3 误伤；保守 7 次、0/0，均由原始配对终局独立核对。
原 Geometry/Bounded Geometry 持续 3 步，Gate6 为 6 步，随机为 1 步；首步命令、实际有效编辑步数与夹爪/接触来自 branch.rows。
branch_progress_only_mm_3/6/12 是单分支内相对分叉前的阶段距离变化。缺少完整 canonical NOOP 后续状态时，这些字段不作为配对物理直接效应。
反馈矩阵 rows.comparison 保存每窗口 closed_mm、fixed_mm、interaction_mm；terminal_closed/fixed/interaction 保存终局差。主反馈矩阵的脉冲持续 1 步，参考窗口分别 3/6/12 步，不能混并。
预警 risk_score 使用记录的 OOF alarm_score；报警是否实际触发由相同每回合两次/间隔20步规则逐步重算，49 次，完整时间戳在 WARNING_JOINT_OOF_WITH_ACTUAL_BUDGET_ALARMS.csv。
response_probe_source 由 archive_response_probe 与 virtual_response_probe 区分。归档第二步指令为教师变量，部署估计器尚未验证。Task 8 指存储索引8，另有索引7统计供人工对应。
perturbation_magnitude_mm 仅代表15mm stress；procedural_jitter_mm 和 combined_object_offset_mm 单独列出，避免把两种不同偏移当成同一剂量。

安全与一致性
本次仅导出与验证，未启动任何训练、模型推理、环境重放或干预，也未停止现有作业。冻结 400 世界的计划、状态和结果不作读取或导出。
pack_gct_icml_audit.py 以提供脚本为基础，在导出目录加入 .json.gz、完整来源 SHA、目录级冻结排除、数值 NPZ 图像剔除和整文件敏感信息排除。原代码和实验文件不被修改。
每个 ZIP 的 AUDIT_MANIFEST.json 都能按 source_path 联结回原文件。普通结果和代码要求 sha256_original == sha256_snapshot，只有剔除图像成员的 NPZ 可以不同。
