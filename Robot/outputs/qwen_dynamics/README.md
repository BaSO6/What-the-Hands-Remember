# 从表示重叠到有方向的跨事实响应

[八页报告](output/pdf/Qwen_dynamics_zh.pdf)　·　[HTML](report.html)　·　[实验计划](design/plan.txt)　·　[追加干预记录](design/supplement.txt)

仅用虚构城镇登记表。原有 A、B 组的数值在新代码中重新计算，旧文件保留在 design/previous.csv。C 是本次新建的 32 条事实，使用同一任务、同一模型与同一词表。这里的分组计划是本地记录，有旧数据作为先验，未接受外部预注册。每组有 992 种有序非对角配对，两个种子，每种干预均保留正负数值与对角线。报告将同一来源的两个种子和所有目标作为一块，区间仅覆盖来源重采样的不确定性。

## 最快复算原始向量

只要 recalculate.py 和 results/raw_vectors.npz 两个文件，放在同一目录也可直接运行。Python 加 NumPy 即可，输出 ranks.csv、geometry.csv。前者是先在每个来源内部按 31 个目标取 Spearman 相关，再平均来源的结果。后者保留逐对数值。绝对值先于候选与种子平均。

```bash
python recalculate.py
```

每个 NPZ 字段以前缀 A、B 或 C 加下划线开头。source、target、anchor、control 为未取平均的原始 FP32 激活，轴依次是事实或参照编号、问法 2、状态 5、末层 MLP 通道 4864。五个状态依次为颜色预测位置、给定 red、blue、green、gold 后预测图案的位置。颜色位置权重为 1/2，其余各 1/8。来源 k 对应 anchor[k//4]。semantic 是 MiniLM 单位向量，label 是 4 × 颜色编号 + 图案编号。true 字段为原始探针下所有候选的背景调整得分差，轴为种子、来源、目标、候选 16，它包括未指定为真答案的诊断候选。teacher 为两臂叶概率，轴为条件、来源、颜色、图案。

### 表示相近且梯度近乎正交的交叉检查

joint.py 从每个来源挑出按加权激活差余弦绝对值排名前 8 的目标，按单个种子的 |cos| < 0.05 做描述性分组。cos 是初始负损失变化梯度与目标背景调整探针梯度的余弦，只涉及 B₀，因为此时 A 的梯度为零。它与两条独立训练损失梯度之间的余弦有区别。全部 5,952 条记录保留在 joint.csv，top8 与 near 是事后标记。两项都满足的 A、B、C 记录有 124、84、107 条，其中正向 64、45、52 条。阈值无普适性，这项结果不作显著性检验。

## 复查已运行的实验

使用 Python 3.10.20、macOS arm64、CPU。下列分析会写入原名结果文件，建议在解压副本中运行。verify.py 只读检查数据完整性。不同系统的浮点微差可能改变极小响应的符号，SHA256SUMS.txt 用于验证存档字节。激活与参数文件使用 safetensors，NumPy 包没有 pickle 对象。

```bash
python -m pip install -r requirements.txt
python verify.py
python analyze.py
python joint.py
```

## 复现实验训练

下列流程只用内附的冻结层特征，包含真实 LoRA 优化和独立探针推理。特征刚好位于最后可训练层，冻结底座不受更新影响。core.py 和 followup.py 沿用上一轮的公共定义，此处作为导入模块使用。common.py 将特征目录设为包内 features。完整模型复核另见下文。

```bash
python paired.py A B C
for panel in A B C
do
  python block.py "$panel"
  python trajectory.py trajectory "$panel"
  python trajectory.py integrate "$panel"
  python feedback.py "$panel"
  python choices.py "$panel"
  python check_fd.py "$panel"
done
python geometry.py
python recalculate.py
python joint.py
python analyze.py
python verify.py
```

## 逐项数据说明

| 文件 | 含义 |
| --- | --- |
| design/facts*.json | 实体、真实徽记、Teacher 输入、训练问法、未训练探针。test、new、fresh 对应 A、B、C |
| optimizer_*.csv | 等频交换的真实训练。有符号 raw、adjusted、step1、初始内积 grad、直接因子展开 factor。rot=1 表示旋转，cycle=1 表示监督循环移位 |
| blocks_*.csv | 四维子空间的二阶矩共享。base、early、late、all 后的 0 或 1 表示旋转与否。s1 到 s16 为原始坐标的逐步差 |
| activation_*.csv | 探针端改动。effect 为正确徽记有符号响应，strength 为全部候选平均绝对响应。zero 表示去掉来源投影后在正交补补回长度 |
| candidates_*.npz | 种子 × 来源 × 干预 × 目标 × 候选，干预顺序为 intact、zero、sham、reflect、half |
| trajectory_*.csv | 单来源原始得分。fb 为含优化器状态的参考切线，y 为实测差，lin_ab、lin_W 为报告中 L、K，lin_replay 为把初始切线外推的整段梯度送回优化器后在参数空间线性读出，replay 为相同重放后的实际读出 |
| feedback_*.csv | 单来源冻结反馈，以及改颜色边缘分布再改图案条件分布的有序干预。color、icon 为投影，actual_color、actual_icon 为三次真实训练得到的顺序增量 |
| path_*.npz | nodes 列为积分阶数、λ、权重。阶数为 0 的行用于诊断。path 轴为来源、节点、值或导数、目标 |
| fd_*.csv、full.csv | 三个混合比例的独立中心差分，与完整 FP32 Qwen 重训的抽查。full 包含两种参数坐标下 C 组第 0 个来源、种子 7219 的全部目标 |
| choices_*.csv | 逐探针完整徽记选择。hard 是追加确定标签交换，arm0 中来源学循环后的标签，arm1 中来源学登记表标签。其余列 raw_both 和 adjusted_both 是跨问法平均，在两行中重复 |
| summaries.csv、flip_threshold.csv | 干预差和按来源重采样的区间，以及不同幅度门槛下的翻转率。主分析不设门槛 |
| dynamics.csv、profile.csv、integrals.csv | 幅度比、误差、沿路径的斜率、数值积分 |
| accuracy.csv、checks.csv、fd_summary.csv | 完整答案正确率、内部数值一致性、独立差分误差 |

## 可选的完整模型复核

底座权重未打包。prepare_weights.py 可下载 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 和 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 的固定快照并验证 SHA-256。本机已有相同权重，位于 Robot/work/lm_coupling_20261214。full.py 使用包内 Teacher 表，Student 的每个训练步和每次探针读出均运行完整 Transformer。

```bash
export WS="$PWD/weights"
python prepare_weights.py
python full.py "$WS/Qwen2.5-0.5B-Instruct"
```

如需重建所有特征，可在单独副本中使用 cache.py、cache_extra.py 和 cache_c.py。plan.sha256 锁定了当初的 A、B 输入特征，跨硬件重建可能无法逐字节一致。对新特征先比较误差，若另开实验需另存新清单。report.py 生成本次存档的 HTML，文字是针对本轮结果的固定解释。print.cjs 用 Playwright 和本地 Chrome 在 ROOT 指定的目录内打印 A4 PDF。
