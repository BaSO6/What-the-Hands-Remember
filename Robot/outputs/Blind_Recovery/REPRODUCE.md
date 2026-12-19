# 离线复算与记录

本目录在 Python 3.10.20、NumPy 1.26.4 下核过。无需云账号即可复算物理指标和模型决策。复算使用保存的模型打分，无需重新下载权重。解压后在 Blind_Recovery 目录运行以下命令。

```bash
bash run/verify_all.sh
```

可用环境变量 PYTHON 指向带 NumPy 的解释器。完整检查将读取约 600 MB 轨迹，核对锁定的输入与动作、重算物理阈值、模型候选决策、配对统计、镜像世界、确认组与最后一组。正常结束显示 All checks passed。[本地运行日志](logs/verification.log)。另可执行 `shasum -a 256 -c SHA256SUMS.txt` 检查整个目录。不要在原档案覆盖运行写入和开分脚本。

## 按问题定位文件

| 问题 | 入口 |
|---|---|
| 如何写入和读出 | run/seal.py、run/bytes.py、run/confirm_write.py、run/one_shot.py |
| 33 个程序及其反例 | run/witness.py、tables/witness.json、run/compression.py、tables/compression.json |
| 写入距离的探索 | run/abstract_check.py，使用抽象全空间。看过条件规则族后才决定新关系写法 |
| 首轮为何失败 | results/summary.json、results/detail.json、results/main_*_rules.csv、results/main_*_scores.csv |
| 12 个新条件及反向 12 个 | tables/novel_language.json、tables/transfer_language.json、tables/task24.json、results/confirm/report.json |
| 只换条件 / 只换选择器 | run/attribution.py、results/confirm/attribution.json |
| 最后 48 句话 | tables/role_questions.json 为实际输入，tables/role_key.json 为实际题面配套的答案 |
| 最后同分数解码 | run/roles.py、run/role_decide.py、run/role_eval.py、results/roles/*/roles.jsonl |
| 逐例核验 | inspect.html。重建命令为 `python3 -B run/example.py`。示例浏览器的计算完全在本地 |
| 按物理轨迹复核 | phys/README_ZH.md、phys/confirm/README_ZH.md、phys/blindshift/README_ZH.md |
| 推理成本 | results/compute.csv，包括开发校准和正式模型打分。calls 是批处理前的不同输入条数，seconds 为批处理时间分摊合计，不是端到端延迟或账单 |

## 一次动作的实现边界

在本目录把 run 加入 PYTHONPATH 后可引用 `one_shot.decide_once(memory, command, get_scores, scheme)`。memory 是当前场景的一份二进制记录，长度为 1 或 2。command 是后到的英文条件指令。get_scores 是用户指定模型的回调，每次按 A、B、C、D 顺序返回四个候选首词的原始分数。scheme 指明 1 字节的共享码本，默认 relation。接口总共调用回调 24 次，输出 program、cup、mm 与 action，完全不读取物理终点。回调如需适配其他模型应分别核验单词切分与候选偏差。单文件自测用归档的候选分数验证读出结果。真实模型重跑仍需权重及加载环境。

## 云端重跑说明

本轮在华为云既有工作区运行，两个模型在独立 A100-SXM4-80GB 上执行。Qwen4-35B-A3B 的 ngram embedding 放到主机端，Gemma-4-12B-it 整体驻卡。加载配置在 base/engine_h.py、gemma/environment.json、qwen/environment.json。原引擎包含另一项双杯工作的 L/R 默认说明。本次通过 run/bank.py 临时替换为每项任务的实际字母或数字选项。以 JSONL 的 tokens、ids 和 scores 为准。数字的空格前缀在两模型均为双词元，第一次开发组检查主动停止，修正为只用单词元数字，未删除已完成的直接提示结果。冻结的模型与程序不参与参数更新。没有随包分发模型权重和第三方物理资产。

- 各 start.sh 指向这台云主机的目录结构，属于记录，不是通用安装器。若需重放推理，应在空目录配置本地权重、原引擎和物理依赖，另存输出。初始轮先运行 seal，再做 infer、calibrate、schedule、hold、extra、带 new 的 extra，随后是 decide 与 newdecide。确认组先 confirm_write，再 confirm_gpu、confirm_decide。最后是 roles 和 role_decide。
- 首轮 2 字节写入先于实际测试题上传。1 字节附加映射在抽象枚举上计算，首轮导出在模型开始推理后、打开成绩前。确认组各码本及记忆在新语言入云前锁定。问题生成器看到任务定义，预测代码只使用无答案的乱序题目及公开菜单。主组与确认组先完成物理分支封存，动作锁定后才输出终点 CSV。此流程防止无意混用，未使用外部托管或系统级盲化。
- 最后一组复用了已开分的 384 个物理场景。新措辞的模型预测与打分分离。实际推理使用的 48 句在生成器后续润色前已发出。按当时的随机 ID 还原题面后，原答案文件的完整 SHA-256 恰为 `97990f763348a317554aca9777d4f79fb9c85601ded56a46892b1b2a8929d7aa`，见 tables/role_key.json。run/final_language.py 和 tables/final_language.json 是后续润色的未测措辞，不参与评分。没有将其成绩计入任何对照。
- 首轮标识符为 2 × 槽位 + 方向位，槽位从 0 到 2，方向位 0 负 Y、1 正 Y。JSON 中的 actions 十六进制数组按 ids 顺序、再按物理初态顺序排列，每项 1 字节，表示动作。该文件是预测日志，不计作上层的输入记忆。每项动作的成败按 endpoints.csv 指定目标列 success0、success1 或 success2 查询。
- 程序四元组在排除题和条件题的含义不同。排除题依次为排除轴、排除名次、选择轴、选择名次。条件题依次为两个待比较描述、真后件与假后件。后者的 0 和 2 表示最早和最后，3 和 5 表示横向绝对误差最小和最大，6 和 8 表示最小三维间距的最小和最大。顺序在每一轴内均从小到大。

云上 CPU 与本地分别计算的 summary、detail、boundary、confirm/report、roles/report、roles/decomposition 六份 JSON 的 SHA-256 逐项一致。
