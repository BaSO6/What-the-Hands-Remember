# 同一只杯子，换个说法还能拿对吗？

2026-12-18　技术路线与开发数据。请先读[六页研究方案](技术路线.pdf)。[可编辑 HTML](技术路线.html) 依赖同包 pilot/frames 图片，支持 A4 打印。

[收尾清单与新增捷径检查](study/收尾清单.md)　原型每轮只看标记和最后一闪，也可答对 144/144 条查询。正式实验须加入身份换位和相同首尾的区间顺序对照。

## 结论和状态

**待检验的问题**是写入时不知道具体指令的多模态模型，在短记忆下能否同时支持指向同一目标的不同表达依据。主比较固定目标、当前图、物理初态、执行器和读取模型。用同一类指代内部的改写估计背景波动。主检验、门槛和样本量算例在方案第 3、6 页，尚未公开预注册。

**本包已有**旧归档复算、MuJoCo 双杯物理开发数据、规则正负对照和两阶段离线计分接口。没有 Qwen4、Gemma、MOSAIC、完整 Panda 或真机的新成绩。未打包模型、推理服务、完整训练环境或受限的第三方仿真资产。使用同一物理轨迹回答更多文本问题不会增加试验的独立样本数。末帧相同的开发场景可以靠左右位置解题，身份换位及非末次顺序测试仍待实施。

## 从猜想到文件

| 查询 | 已有材料 | 如何使用 |
|---|---|---|
| 均值能否掩盖大量逐例变化 | [两千对终局](old_pairs/paired.csv) · [逐条复算](old_pairs/count.py) | 旧起点 WF3 与 Correct3。既有四个控制器共 8,000 条。原始摘录取自 Robot/outputs/ACL_KV_20261215/formal/preserve/frozen_states.csv。 |
| 哪些关系值得保留 | [22 项证据](evidence/README_ZH.md) · [原路径与用途](evidence/index.csv) · [73 份文件校验](evidence/files.csv) | 核心 E02、E15、E17、E19、E20。机制、GUI、数值稳定性和附录分组保留。非穷尽备份。 |
| 历史对纠错是否有增益 | [740 行选择](recovery/selector_decisions.csv) · [逐方法](recovery/selector_results.csv) · [打乱](recovery/selector_contrasts.csv) | 来源 Robot/outputs/Recovery_Decisions。E1 五种方法各 40 行，去任务 02 后五种各 36 行，GCT40 三种各 120 行。世界总数为 40 与 120。去任务子集重叠。另附[具身的 19 份归档清单](recovery/具身归档清单.csv)，来源 outputs/MOSAIC_Audit/archive_index.csv。 |
| 旧模型是否显示稳定的指令特异性 | [64 对等幅移植](transfer/README_ZH.md) | 配对双差的描述区间跨零，不能做正例。 |
| 选对目标能否真的抓起来 | [接触试验](physics/README_ZH.md) · [终局表](physics/branches.csv) | 保存完整初态、三组轨迹、逐杯判据。调试过 12 个初态，正式测试排除。 |
| 删除标记与删除顺序会怎样 | [按类别结果](pilot/reference/metrics.csv) · [逐条得分](pilot/reference/branches_scores.csv) · [主要对比](pilot/reference/branches_scores_paired.json) | RGB 规则检测、两格记录和固定语法。每种设置各 576 条查询，共用 12 个物理初态。非自然模型结果。 |
| 16 字节理论上能否写全八轮 | [显式协议对照](study/code_control.csv) · [实现](study/code_control.py) | 每轮一对 L/R 字符，使用已知编码、颜色与句式。不同预算都实际写入 16 字节。每种预算 144 次查分，两个设置复用初态与表达。 |
| 怎样接入新模型 | [离线接口](study/protocol.py) · [主指标](pilot/metric.py) · [逐类和救伤](study/diagnostic.py) | 用独立空会话写、读，模型提供方自行选择。代码只构建请求、核对返回和评分。 |

## 一条命令复核

在解压后的 Instruction_Memory 目录，使用已安装 NumPy 和 Pillow 的 Python 3.10 或更高版本，运行下列命令。只核验存档不需要 MuJoCo、GPU 或原工作区。入口会先检查随包 SHA-256，再复制到临时目录运行，避免改写原件。

```bash
python3 -B verify.py
```

- 复算旧闭环、静态移植、选择器、RGB 规则与八轮显式码。用轨迹重算提杯成败。用恒答测试请求完整性。历史索引只重建路径与校验，不重新训练 22 项旧实验。
- [物理重跑说明](physics/README_ZH.md) 给出锁定的 XML 与 MuJoCo 版本。若重渲染，按说明准备杯子 XML 和 Pillow，执行 `python3 -B pilot/render.py --asset porcelain_mug.xml --out new_render`。GPU 或渲染后端变更可影响像素哈希。
- 单独运行 `pilot/panel.py` 默认重建 pilot/reference。mask_B 隐去标记，mask_T 隐去顺序，swap_B 与 swap_T 分别反转。无信息时选左。*_selectivity.csv 是两个有方向的消融差，*_scores_paired.csv 的 D 统计跨类与类内分歧，两种量定义不同。
- [740 行复算](recovery/check.py) 在临时目录重拟合。E14 的历史 GRU 使用另一套评测。不得与全菜单的选择器数字混用。

## 新模型开发接口

附带的八轮输入由同一物理场景的四段历史有放回抽取，固定开发种子。仅用于接口检查。正式评估应冻结独立新生成器，均衡组合和查询轮次，使用未见物体、句式与布局。开发接口提前告诉写入者任务家族，隐藏具体问题、目标与轮次。禁止将目录或评分文件作为模型上下文。

1. 执行 `python3 -B study/protocol.py write NEW_DIR`，目标目录须尚不存在。writer_inputs.jsonl 中每项只有请求编号、写入提示和按轮排列的图片键。调度程序从 pilot/frames 按键加载 PNG，每轮七帧，按顺序只传像素和提示。编号仅用于关联，文件名与键均不发送。模型输出保存为 NEW_DIR/writer_outputs.jsonl，每行形如 `{"id":"原请求编号","output":"原始文本"}`，不自动修剪写入结果。
2. 执行 `python3 -B study/protocol.py read NEW_DIR`。程序先固化 memory.bin 和 seal.jsonl，再生成同历史、同目标的配对问题。reader_inputs.jsonl 只传 current 对应的当前图和 prompt 的文本。每题重开会话，不传写入视频或其他回答。reader_outputs.jsonl 使用同一格式，只接受去除首尾空白后为 L 或 R 的回复。评分程序与推理程序应分离，private_* 不进入推理侧。
3. 执行 `python3 -B study/protocol.py score NEW_DIR`。缺失或重复请求会报错。无效写入或无效动作按失败。各物理设置输出逐条表、*_paired.json、*_paired.csv 和 *_diagnostic.json。short_minus_long 为主差，描述性区间以独立场景配对重抽。决策率、执行率、无效、共同成功及单双向变化另报。正式运行前将写入摘要、模型版次与随机数配置封存到外部只读日志。当前接口用于开发，未提供防篡改服务。
4. 记录总字节、实际写入长度、共享规则、图像输入、推理时间和显存。不同模型的令牌成本单列。物理分支只有在确定性固定技能只接收 L/R、执行器起始状态及随机源相同的条件下可复用。

包内仅收录与决策有关的证据摘录。原稿、旧仿真存档、正式测试及第三方模型权重均未更改。外部来源以研究方案内嵌链接为准。
