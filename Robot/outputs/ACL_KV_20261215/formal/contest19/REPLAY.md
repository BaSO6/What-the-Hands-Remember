# 如何核验正式测试

在空目录中做 CPU 复算。SOURCE 填写为项目的 outputs/ACL_KV_20261215/formal 绝对路径。需要 Python、NumPy、SciPy 和 Bash，不依赖 GPU、模型、网络或基准图像。

```bash
(cd "$SOURCE" && shasum -a 256 -c contest19_raw.sha)
mkdir -p work/acl_kv_20261215
cd work/acl_kv_20261215
unzip -q "$SOURCE/contest19_raw.zip"
shasum -a 256 -c files.sha > /dev/null
PYTHON=python3 bash formal/replay19.sh
```

脚本将表格与交互页放到新目录的 outputs/ACL_KV_20261215/formal/contest19。保留了模型逐题输出、原始计时、规则、预设方案、代码与文件摘要。可检查每题计费、字母解析、OCR 评分、样本开销、图像聚类配对区间、移除长尾后的结论。历史运行的 CPU 复算不等于重新执行模型。对照本轮使用 Python 3.10.20、NumPy 2.2.6 的重放记录。单独的 CATR 开发和训练筛选包见 [CATR 原始记录](../catlab19/raw.zip)。

## 归档结构

- formal/transfer18/os19、ocr19、catconfirm19 分别为 ScienceQA 对 OScaR、OCRBench 对 OScaR、ScienceQA 对 CATR。每个目录有 plan.json、lock.sha、日志和按原始行号保存的 test。i 为从 0 开始的行号，key 为 RGB 指纹，qid 为题目指纹。fresh 以不同分片的 RGB 是否重复计算。arms.bf、pub、single 分别为本路径参考、公开方法适配和候选。CATR 中 single 对应 z175。原始选择题计数和金标在 os19/choices.json，CPU 评分时不读题面。
- formal/transfer18/probe19 为独立选层对照。它使用额外 V 候选与局部探针，不属于上述单次编码的正式测试。重新执行其原始 GPU 计算还需要 [CATR 归档](../catlab19/raw.zip)中的筛选记录。首次 teacher 查询发生在无教师选层已经冻结之后。真实梯度只用来诊断。
- formal/contest_stats19.py、cost19.py、dyn_stats19.py、extra_score19.py、oscheck19.py 和 explore19.py 为离线脚本。CSV 中 bpe 按整批数据的总位数 / 总标量计，first 与 full 在汇总时分别加预填充和编码，单位毫秒。各配对差均为改造版减对应对照。峰值是 PyTorch 的进程内显存分配峰值，单位十进制 MB。不同方法基于同一题，不把重复图的多个问题视作独立证据。
- 原始执行使用 ModelArts A100、Python 3.12 与本地依赖。os19/inputs.sha 记录模型和数据摘要。重跑推理需要另行准备 Qwen3-VL-4B-Instruct、ScienceQA-IMG、OCRBench、OScaR 提交 d2109f573da841151355976b66b06dade991388b 以及 Python 依赖，不在压缩包内。外部权重不参与 CPU 重放。GPU 推理源文件依赖归档中的相对路径，复现实验时使用空输出目录保留已有的结果。
- OCRBench 的第一进程按固定洗牌顺序执行。第二进程在同卡的其他工作完成后，反向处理未计算的问题，保留一段缓冲以防同一题重复。每题三个方法在同一进程、同一张卡上完成。调度记录及脚本摘要见 ocr19/help.plan、help.sha 与 backfill19.py。测试期间没有按分数选行。执行顺序及指纹可由日志与原记录核对。
- formal/transfer18/follow19 是 320 张新训练图的第二步实验。先完成自然生成和计时，再统一输入 BF16 的首 token，分析第二步。merge19 为 2,017 道 ScienceQA 测试题的首步概率分解。boundary19 为 568 道 OCRBench 测试题的第二步压缩位置干预。后三项和 discord19.py 的事后分组都不更改正式计分。
- follow_stats19.py、merge_stats19.py、boundary_stats19.py 和 discord19.py 分别生成对应表。reference_partition.csv 和 reference_switches.csv 中的 KL 降低量以原适配减候选计算，share 为相对全测试净降低量的贡献。这里的 unchanged 已包含 both_right 和 both_wrong，不能重复相加。merge_means 的 weighted_choices 为 BF16 有效选项概率乘以条件选项 KL，alias 为同一选项内的带空格与不带空格两种 token 条件散度的加权和。
- 包内的 GPU 记录用于复核，不含外部模型、数据、第三方 OScaR 仓库或远端运行环境。复算时核对所有归档文件 SHA-256 并在空目录生成各表与逐题浏览器，再按字节比较。原始完整性与 CPU 重放结果见 [replay.log](replay.log)。
- late19 使用 512 张独立训练图做完整提示预填充，只有第二个输出开始使用缓存。late_stats19.py 统计该组数据。state_stats19.py 在 probe19 的 192 张图上做事后置换诊断，state_alignment.csv 中的 p_joint16、p_stratified_joint16 分别是完全置换和在相同压缩块数内置换的双侧 p 值，均按全部 16 个比较校正。这些探索性分析均未参与三项正式模型评分。
- ocr_losses19.py 对齐完整生成序列，记录首次出现不同 token 的 1 起算位置。0 表示两个序列相同。Doc+KIE 为文档问答及关键信息提取的合并统计，与各自单项有重复。每题最多计一次首次分歧。
- 逐题浏览器的三个页面已在离线 Chrome 用真实数据检验。三个页面依次应显示 2,017、1,000、2,017 题。选择“命中状态改变”应分别剩下 93、89、11 题。选择不与训练或验证图像重复时，应分别显示 1,375、1,000、1,375 题。
