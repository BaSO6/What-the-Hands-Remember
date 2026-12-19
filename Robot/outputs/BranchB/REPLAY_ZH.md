# 复算和数据来源

在 BranchB 目录运行。离线重算需要 Python 3.10、NumPy 1.26.4、Pillow 12.2.0。无需模型权重。清单覆盖封存数据和脚本。

```bash
shasum -a 256 -c SHA256SUMS.txt
PYTHON=python3 bash verify.sh
python3 -B diagnostic.py
python3 -B tables.py
python3 -B viewer.py
```

原工作区可设 PYTHON=../../work/action_sim/.venv/bin/python。关闭 Python 断言会破坏若干检查，勿使用 -O。若操作系统没有 shasum，可使用 sha256sum -c SHA256SUMS.txt。

## 输入如何进入流程

1. [官方分片](https://droid-dataset.github.io/droid/the-droid-dataset)与[补充标注](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837)的下载、校验、路径匹配分别在 droid/README_ZH.md 与 droid/EXTRA_ZH.md。原始数据、模型权重和模型环境留在华为云，不在复算包。压缩图像依据同一批公开 DROID 数据生成，仅供本地研究复核。原数据和权重仍适用各自许可。
2. PROTOCOL_ZH.md、protocol.sha256 和 logs/frozen.txt 记录内部冻结。phys/method.lock 约束动力学与评分。memory.py 的 build 只收到组内录像号，不接收指令内容，按既定规则写二进制。payload.lock 先封存所有档案，release.lock 再绑定问题表。数据准备进程为了判定有两种描述会读取元数据；该隔离由代码数据流保证，没有独立第三方盲管。questions.json、groups.json、droid/index.jsonl、droid/extra.jsonl 允许核对每句出处。
3. 推理脚本 inference.lock 固定。两个推理进程用同一台华为云主机的两张 A100，每个模型一张。start.sh p0 wait 在已部署的原环境调用本地权重，P0 的四个条件各用相同的四次轮转。stages.sh 等两个输出齐备后依次计算 P0、P1，保存 p0.lock 和 p1.lock，才允许 P2 推理。P1 使用 P0 已封存的输出，不重复抽样。semantic.lock 在 P0 结束与人工描述对照评分前封存两次模型文本盲审；未招募人工审校。analysis.lock 在 P0 完成之前锁定计分器和 P2 统计。close.sh 等 P2 输出后复算。日志使用主机时间，UTC 加八小时为北京时间。
4. verify.sh 逐项查验分片索引映射、记忆二进制哈希、提交的关节角、100 条动力学轨迹、终点判据、所有模型分数和统计汇总。它从保存的首词 logits 开始，无需重跑 GPU。--full 还需原始 episodes 目录，用于云端重建画面和压缩记忆。phys/audit_trace.py 独立核查所有低层控制输入和 10,000 个执行与目标配对。不能把 10,000 或 136 个问题计为独立实机试验。
5. 如需从头复现，请在独立的空目录按同一结构启动，避免修改封存记录。权重、robosuite、MuJoCo 资产及原始分片另备。完整轨迹校验以 phys/README_ZH.md 为准。engine_h.py 来自项目已有本地推理环境，只加载本地视觉模型。没有将历史试验的纠错输出作为新结果。

## 读表约定

- 组、槽、问题和录像 ID 在 CSV 中从 0 开始。网页组号从 1 开始。每条两种说法按来源顺序排列。
- U 为首中尾，L 为末三帧，W 为对比其它记录后选三帧。W11 的两个数字依次表示是否加入逐条逆向匹配、是否减去中性指令得分。U00 与 U-direct 除标准化细节外同属直接提示。F 为第二个正向提示。ensemble 对 D、F 的标准化分数平均。wrongA 轮换中性对照，wrongLink 轮换视觉和关节绑定。中性输入也占用计算。
- by_question.csv 和 comparisons.csv 用已封存的 decisions.json 生成。diagnostic.json 是事后核查，包含同分重算、单尾帧对照、失误分解及不同方法可挽救错误的并集。不能依据终局挑表现最好的方法上线。p2.json 为正式协议下的全表，保存所有方法、留一消融、Shapley、交互和持续使用的原始预算。

**技术记录**　封存版 score.py 的二次比较函数只能给纯数值列表做 allclose，P2 资源消耗表包含字典列表。首次计算和统计方法保持原代码。复核由 recheck.py 调用同一个 factorial.p2，仅将结果写入函数替换成只读递归比较器，逐节点检查字典、列表和数字。未修改事前脚本或阈值。封存推理引擎的历史 reader 字段沿用了旧测试描述。本次真正执行的是 infer.py 的 D 与 F 四个字母、I 两个词的受限打分；具体词元编号见两个 engine.json 的 ids，自由首词保存在逐项表中。
