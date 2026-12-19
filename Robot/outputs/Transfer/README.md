# 动作步与注意力头的权重能否分开校准

这是 [G8 主实验](../Geometry/REPORT_ZH.md) 完成后的独立补充分析。此处两组共 44 个状态都视为开发数据，沿用已核验的 G8 仿真记录、未压缩概率和同格式 Fisher。仅三个附加方案重新编码与推理。每个状态的三份候选包分别独立评估，实际部署一次只需要一份。没有把同一状态下候选的最优结果拼起来。

## 推导

记在第 $j$ 步，从一个分支向另一个分支移动的概率为 $u$，对应单时刻位置距离为 $d_j$。这两个分支的能量距离平方为 $2d_j u^2$。因此，若跨任务时各步未知的概率转移方差相同，且分支间距可用单档物理干预近似，保护权重就应随 $d_j$ 变动。适用于下游分支效果近似可以忽略的局部情况。多个步骤同时变化时，需要另外考虑交叉项和前缀概率。

对校准状态 $s$，记按步和头分组的 Fisher 迹为 $F_{sjh}$。令 $f_{sj} = \sum_h F_{sjh}$，单步内头权重 $H_{sjh}=F_{sjh}/f_{sj}$。原始 Fisher 同时使用步敏感性和头敏感性。一旦校准时某轴概率集中，它可能在所有新状态中都被低估。本次固定 $H$，只替换步权。对每个校准状态把下列步权归一化后与 $H$ 相乘，再让四个状态等权，最后混入 10% 均匀权重。

|方案|归一化前步权|观测或假设|
|---|---|---|
|fisher|$f_{sj}$|沿用 G8，原生概率敏感性可迁移|
|equal|1|没有步的先验强弱，仅保留头的相对敏感性|
|transfer|$d_{sj}$|用任务 6 在 1、8 档干预下的平均每档位移估计，夹爪用一次切换|
|root|$d_{sj}\sqrt{f_{sj}}$|概率敏感性的差异在转移后仍部分保留|

这里的物理量来自首拍的位移，主指标仍是五个时刻的位置分布能量距离。首拍距离、各步方差相等、Fisher 迹开方都是待验证的近似。模型、编码器、读出、每包总字节数均沿用 G8 stress。拟合时只使用四个校准状态。每个实际包包含 99,840 字节查询原型、3,072 字节步头权重、16,384 字节均值及混合位宽的 KV、元数据和填充。

## 复核

在本目录执行以下命令。完整性复核仅需 NumPy。与 Geometry 目录并列时，会额外检查每个状态的原始数据、Fisher 因子、缓存来源与总字节数。模拟编码需要 PyTorch 及 G8 的 BF16 输入样例。解码器也可以用于另外三种同格式包。

```sh
python3 -B check.py
python3 -B kv.py encode ../Geometry/example/source.bf16 trial.bin --method transfer
python3 -B kv.py decode trial.bin restored.bf16
```

在原始 Robot 工作区的研究副本内重新生成全部结果时，使用 G8 工作环境，清空副本中本实验的 dev/stress、fresh/stress 和对应结果目录后运行。以下步骤依赖 G7 和 G8 已有的模型文件、前缀输入及仿真记录。结果目录中 audit.csv 由本地 32,064 维 logits 重算生成。归档包含条件因子及哈希，不含模型权重、完整 logits 和 132 份二进制包。

```sh
P=work/g12/py/bin/python
D=outputs/Transfer
$P -B $D/prepare.py
for s in dev fresh; do
  $P -B $D/stress.py "$s" transfer equal root
  $P -B $D/score.py "$s" stress --write
done
$P -B $D/check_local.py dev/stress fresh/stress
$P -B $D/diagnose.py
$P -B $D/single.py
$P -B $D/probe.py
$P -B $D/locate.py
```

## 如何读结果

对照和候选的全量数值在 [两组比较](results/compare.csv)。stable 要求平均误差低于对照、超过半数状态和半数任务获胜、删除任一单个状态后均值仍有优势。差值区间按任务等权重采样，只有 9 个任务。两组有轨迹重叠。

- [逐步贡献](results/steps.csv) 先按 64 种混合策略对概率向量分解，再沿总误差方向投影，定义见 [G8 数学推导](../Geometry/MODEL_ZH.md)。带符号贡献可加。
- [单步隔离](results/single_means.csv) 仅把某一步全部条件概率替换成候选值，其他步骤保持未压缩，重新求联合概率和实际位置分布误差。此处每一步单独测量，不能相加，也不能算作同预算的部署成绩。
- [原型读出](results/y_summary.csv) 中 proxy 用四个校准原型测 Y 步的逐码字损失，头权重按各自状态内条件 Fisher 归一。read 对整包同时解码，再以四个原型读取完整提示缓存。二者均按头对四个状态内加权平方误差取一半均值和一半最大值，再对相应单元求和。y_only 使用真实前缀，执行单步隔离。
- [真实前缀](results/y_real_summary.csv) 中 actual_read 保留真实前缀及后缀，运行原始 BF16 注意力，在输出投影前截取各头，按条件 Fisher 头权重的四状态平均和表内原始前缀质量加权求平方误差。uniform_read 头等权。smooth 用真实 BF16 读出，后续按 FP32 计算相对于未压缩的增量，加回原始 BF16 logits。linear 用实测 BF16 logits 增量做一阶 softmax。actual 用真实压缩后的 Y 步条件值。后三项都只改变 Y 步，完整保留其余未压缩条件概率。两类读出实验的精度、后缀、查询与聚合方式有差异，不能只归因于某一种因素。

## 追加的精度对照

[精度对照的设计](PRECISION_ZH.md) 记录在追加推理前。precision.py 在完整 BF16 前向取得注意力读出，对原始分支逐前缀核对 logits 与全模型记录，对每个量化分支逐前缀核对与先前的 BF16 实测 logits 逐位相同。随后用相同 BF16 读出和 FP32 下游计算取代原输出。FP32 矩阵乘法按该状态的前缀批处理，BF16 保留单前缀原计算。所有方法共享该设置，涉及精度及实现路径变化。各自包只读一次，在所有前缀共用。唯一不变的动作步是压缩前已发生的 X。

结果在 [各精度的成对比较](results/precision_pairs.csv)、[各精度的平均值](results/precision_means.csv) 和 [未压缩参照改变的逐状态影响](results/shift.csv)。精度对照复核命令为 `python3 -B verify_precision.py`，只需 NumPy。工作区完整运行时，在前面命令之后运行下列步骤。

```sh
$P -B $D/precision.py
$P -B $D/precision_audit.py
$P -B $D/precision_score.py
$P -B $D/verify_precision.py
```

precision_audit.py 通过 PyTorch 从另存的每个完整词表重新计算两套 softmax，核对逐步条件概率和贪心动作。本地 FP32 记录只含在原始前缀树相关节点上的鉴别信息，不能用于估计完整动作树之外的效应。FP32 权重、激活和输出的临时内存以及计算时间没有纳入提示 KV 预算。因此本实验只能比较同等持久缓存字节数下的物理保真。

[readout.py](readout.py) 提供与 precision.py 同公式的 PyTorch 模块，供内部模型接入测试。构造 `tail = FloatTail(last_block, final_norm, lm_head)`，在已有第一步之后，把末层进入注意力之前的残差及其输出投影之前的注意力张量输入 `logits = tail(residual, attention)`。两个张量形状一致，末维 4096。仅用于本实验无偏置且 RMSNorm epsilon 为 1e-6 的 SwiGLU 模型，不启用自动混合精度。该模块保留额外的浮点权重，不能把相同 KV 字节理解为相同端到端显存。test_readout.py 以两个输入形状对比独立的 PyTorch 实现。实际实验用 precision.py 的批量读出，单条推理时浮点舍入可能不同。可选运行 `python3 -B strata.py` 重算精度分组，合并统计非独立样本，不用于选择方法。
