# 24任务单源迁移：实际结果

更新时间戳：1794213115.0358622

只将已落盘有效结果计入，未完成不计作失败。

源数据：{'episodes': 12, 'successes': 6, 'only_task': 'T01', 'data_scope': 'new frozen-agent stochastic rollouts only'}

| 模型与评估提示 | 已完成 | 成功 | 其他23任务：救回/损害 | 配对成功率差 |
|---|---:|---:|---:|---:|
| base_catalog | 0 | 0 | —/— | — |
| base_single | 24 | 3 | —/— | — |
| rl_llm_catalog_single | 24 | 3 | 0/0 | 0.0 |
| rl_llm_single_single | 24 | 4 | 1/0 | 0.043478260869565216 |
| sft_llm_catalog_single | 24 | 3 | 0/0 | 0.0 |
| sft_llm_single_single | 24 | 2 | 0/1 | -0.043478260869565216 |

已训练模型：4/8；重诊断：0/54；物理分支任务：0/6。
配对初始状态检查：96 对，全部一致：True。

主要比较保持相同评估提示。目录条件与单提示条件要分别对照各自基线。不能把条件 KL 或中间量下降直接解释为成功率提升。

## 逐任务成功数

| 任务 | base_catalog | base_single | rl_llm_catalog_single | rl_llm_single_single | sft_llm_catalog_single | sft_llm_single_single |
|---|---:|---:|---:|---:|---:|---:|
| T01 pick up the black bowl between the plate and the ramekin and place it on the plate | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| T02 pick up the black bowl next to the ramekin and place it on the plate | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T03 pick up the black bowl from table center and place it on the plate | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T04 pick up the black bowl on the cookie box and place it on the plate | 0/0 | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 |
| T05 pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T06 pick up the black bowl on the ramekin and place it on the plate | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 |
| T07 pick up the black bowl next to the cookie box and place it on the plate | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| T08 pick up the black bowl on the stove and place it on the plate | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T09 pick up the alphabet soup and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T10 pick up the cream cheese and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T11 pick up the salad dressing and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T12 pick up the bbq sauce and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T13 pick up the ketchup and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T14 pick up the tomato sauce and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T15 pick up the butter and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T16 pick up the milk and place it in the basket | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T17 open the middle drawer of the cabinet | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T18 put the bowl on the stove | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T19 put the wine bottle on top of the cabinet | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T20 open the top drawer and put the bowl inside | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T21 put the bowl on top of the cabinet | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T22 push the plate to the front of the stove | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T23 put the cream cheese in the bowl | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| T24 turn on the stove | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |