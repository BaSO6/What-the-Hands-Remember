# JointKV 开发实验复算

[中文研究报告](REPORT_ZH.md) · [逐条命令与编辑前后概率](analysis/commands.csv) · [J、CJ 与物理梯度](analysis/operators.npz) · [两前缀编辑的完整分布区间](g2/rotation/intervals.csv)

## 文件与约定

- [analysis/commands.csv](analysis/commands.csv) 按同一个 id 连接 288 个七维实际控制命令、原 token、原生命令质量、表内乘积重配后质量、两前缀 BF16 编辑后质量和五个时刻的接触。g 已转换为 E1 实际执行的 ±1。Rx、Ry、Rz 是输入控制器的局部命令，不等于实测末端转角。编辑后表外质量可以变化，计算完整变化请看 intervals.csv。
- [analysis/operators.npz](analysis/operators.npz) 供后续计算。J 为 BF16 前向对应的代理概率 Jacobian 的正交坐标，p 是表内绝对质量。T 是七个代表 token，C 行按 x,y,z,rx,ry,rz,g 顺序分组，每组内部按代表 token 升序。H 依次为 50、100、150、200、250 ms 的标签。CJ 与 JtH 分别是 C 乘 J、J 转置乘 H 转置。u 每行一个表内绝对边缘约束下的单位最优方向，dp 每列是相应的事件概率导数。所有结果适用于一个触发点。
- [g2/shared/bf16.npz](g2/shared/bf16.npz) 与同目录 fp32.npz 保留路径系数 B、K 和 V 两部分的 Gram 矩阵、下三角因子 F、分解后的 J 及从原始条件梯度构成方向的系数 alpha。给定本机原始梯度矩阵 D，J_raw = diag(p) B D，u_raw = alpha D。无需构造百万阶方阵。fp32 只提升最后一块、末层归一化与输出头，原始输入、后缀和第一步仍由 BF16 前向给定。
- g2/grip 的每个 npz 都对应 13 个固定前缀。g2/rotation 包含每个第六步 token 的基准与干预 logits。后者 fp32 为仅在两条路径读出第六步时采用 FP32 的局部实验，零点也在该精度下计算。其余生成与 BF16 一致。
- [g1/commands.csv](g1/commands.csv) 中 p 聚合全部别名，p_seq 只代表一条 token 序列，p_band 仅统计七个 token 都在 31744–31999 内的路径且不重归一化。logp6 和 lp1…lp7 对应原代表路径，paths 是纳入的前六步别名路径数。greedy_prefix 遇到树外分支会截断。p 为温度 1 全词表固定七步策略下的绝对概率。原生 generate 的提前停止与默认采样参数未用于定义该策略。
- lp/results 使用人工边缘，lp/native 读取旧菜单的真实概率，lp/high 读取新网格的真实概率。先看 [高概率网格的证书说明](lp/HIGH_ZH.md)。[nullspace 示例](nullspace/README.md) 的六事件数据只用于验证数值工具。
- [evidence/runtime.txt](evidence/runtime.txt) 记录本次 Apple MPS 环境。[旧环境清单](evidence/E1_environment.json) 只用来核对模型资源，其历史配置中的世界数与本次读取的 E1_FREEZE.json 分属不同批次。40 个世界均来自后者。
- 包内有高概率网格的原始 BF16 logits、最后一层的输入与缓存、实际 BF16 编辑量。权重、其他原始前向和约 6.4 GiB 逐坐标梯度留在本机 work/g12。大文件对应的 [校验表](evidence/local_sha256.txt) 以 Robot 为相对根目录。权重单独由 weights.py 核验。此前的 ActionGeometry 归档未被修改。

## 只用压缩包核验主要结果

解压后在 JointKV 目录执行。需要 Python 3.10 或更高版本以及 NumPy、PyTorch。以下检查只读取数据，不需要下载模型。请使用可信的本地包并保留 Python 断言。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify_intervention.py
python3 -B verify_jacobian.py
python3 -B factorize.py /tmp/jointkv-factor-check
python3 -B lp/high_bounds.py --out /tmp/jointkv-lp-check
python3 -B lp/prefix_bounds.py --out /tmp/jointkv-lp-check
```

输出目录取尚未使用的路径。可以直接读取下列数组。

```python
import numpy as np
r = np.load("analysis/operators.npz")
print(r["J"].shape, r["CJ"].shape, r["JtH"].shape)
print(np.max(abs(r["CJ"] @ r["u"].T)))
print(np.diag(r["H"] @ r["dp"]))
```

## 本机完整复算

以下命令从 Robot 根目录执行。脚本读取已有 work/e1、cpplus/inputs、outputs/ActionGeometry 和 work/action_sim。仿真环境搭建见 [上轮 README](../ActionGeometry/README.md)。重算到新路径以保留记录。

```bash
P=work/g12/py/bin/python
S=work/action_sim/.venv/bin/python
D=outputs/JointKV
R=work/g12_recheck
mkdir -p "$R/physics"
"$P" -B "$D/weights.py" work/g12 --offline
"$P" -B "$D/native.py"
"$P" -B "$D/verify_scores.py"
"$P" -B "$D/verify_intervention.py" --model --save "$R/intervals.csv"
"$P" -B "$D/verify_jacobian.py" --raw work/g12/derivatives
"$S" -B "$D/replay_new.py" --output "$R/physics"
"$S" -B -m unittest discover -s "$D/lp" -v
"$P" -B -m unittest discover -s "$D/nullspace" -v
"$P" -B "$D/export.py" "$R/analysis"
```

重建模型前向及梯度时使用以下顺序。仅在缺失模型资产时去掉 --offline 以获取公开文件。stream.py 在不同输出目录逐层运行，始终使用单样本、单个动作查询和同一路径的完整历史。pilot.py 的整模交叉检查占用内存较高，普通复算无需执行。

```bash
"$P" -B "$D/stream.py" "$R/strict4"
"$P" -B "$D/stream.py" "$R/other36" --names others
"$P" -B "$D/stream.py" "$R/aliases" --names 31_t01 --expand
"$P" -B "$D/scores.py" "$R/g1" "$R/strict4" "$R/other36" "$R/aliases"
"$P" -B "$D/high_grid.py" "$R/high"
"$P" -B "$D/gate.py" "$R/grip"
"$P" -B "$D/shared.py" "$R/shared"
"$P" -B "$D/rotation.py" "$R/rotation"
"$S" -B "$D/lp/omega.py" --source outputs/ActionGeometry --out "$R/ref"
"$S" -B "$D/lp/native_bounds.py" --g1 "$R/g1" --out "$R/native"
```

high_grid、gate、shared、rotation 默认读取 work/g12 下已冻结的 strict4 或 high/main。若从零构建，在新的工作副本中将前向输出目录设为 work/g12/strict4、work/g12/other36、work/g12/aliases，high_grid 会按需生成 work/g12/high/probe 和 main。成品目录由脚本作为部分输入，重新输出请使用新目录。不同平台、批量形状和舍入方式可能影响贪心分界。

运行记录包括 [输入](evidence/inputs.log)、[整模抽查](evidence/pilot.log)、[梯度与推理差异](evidence/diag.log)、[原生概率核验](verify_scores.log)、[完整缓存回放](evidence/intervention.log)、[原始梯度核验](evidence/jacobian_check.log) 和 [22 项单元测试](evidence/tests.log)。
