# V19 积分预警与物理干预审计（GPU1）

原始独立基线：**0**（失败 0）；完整配对检查点 **0**；第40步用于政策比较 **0**；错误/诊断 **0**。

预测器与阈值冻结于 V16，V19 测试标签没有参与拟合。

## 第40步预警能力

|评分|AUROC|AUPRC|n|失败|
|---|---:|---:|---:|---:|

## 第40步同检查点策略比较

|修正|触发器|干预次数|救援|误伤|净收益|
|---|---|---:|---:|---:|---:|
|geometry_stage|never|0|0|0|0|
|geometry_stage|always|0|0|0|0|
|geometry_stage|integral_joint|0|0|0|0|
|geometry_stage|recent5_joint|0|0|0|0|
|geometry_stage|persistent_entropy|0|0|0|0|
|geometry_stage|v16_action_policy|0|0|0|0|
|geometry_stage|random_hash_10pct|0|0|0|0|
|bounded_geometry|never|0|0|0|0|
|bounded_geometry|always|0|0|0|0|
|bounded_geometry|integral_joint|0|0|0|0|
|bounded_geometry|recent5_joint|0|0|0|0|
|bounded_geometry|persistent_entropy|0|0|0|0|
|bounded_geometry|v16_action_policy|0|0|0|0|
|bounded_geometry|random_hash_10pct|0|0|0|0|

## 预先设定的假设与可否证条件

H1：联合积分风险第40步 AUROC 高于最近5步；失败数少时只报告差值及区间，不强行宣称显著。
H2：积分触发器在相同动作与相同切点下比最近5步触发器有更高的净救援收益；必须同时报告触发次数和预算匹配排名。
H3：物理不利进度积分具有额外预测信息；其阈值未在 V16 校准，不拿 V19 标签调阈值。
H4：修正后 5–20 步的风险与物理距离确实改变；只有配对物理干预才能评估因果影响。
注意：第40步以后的干预轨迹保存了逐步七维动作、策略指标和物理距离；前40步来自原始基线，均可复算。
原始 on-policy 成败与 canonical no-op 成败不同的轨迹不得混作同一潜在结果。
发生完整回放门禁失败的检查点不能归入方法失效。

详见 SUMMARY.json 与各 CSV。
