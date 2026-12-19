# 真实语言模型上的跨知识耦合审计

从 [六页报告](output/pdf/Qwen_coupling_zh.pdf) 或 [HTML 版本](report.html) 开始。报告正文是本次运行的固定记录，不应用于其他设计。所有条件均为虚构的城镇登记表。模型只在本机使用。没有使用真实能力题库、上传用户数据或生成破坏性训练材料。

## 先读结果

| 文件 | 含义 |
| --- | --- |
| design/facts.json | 开发组、A 组和 6 个无关对照的全部事实、独立训练与测量问法 |
| design/facts_extra.json | B 组与 8 个邮局对照 |
| design/protocol.json | 主检验、分布条件、种子、读出和判据 |
| design/protocol_extra.json、alias_plan.json | 追加交换实验和地标改写计划 |
| results/metrics.csv | 各预算、剂量、读出、方法与种子的逐项误差、相关、同号率和平衡同号率 |
| results/all_16step_full.csv | 完整扰动，两个面板和两种实验的原始与扣背景结果，含对角线 |
| results/matrix_*.csv | 16 步响应矩阵。行 k 为训练来源，列 j 为目标，0 到 31 对应 JSON 中的顺序。为显示取两种子平均 |
| results/teacher.csv、trees.json、extra_trees.json | 条件和中性下的正确概率、总变差或 4×4 联合叶分布 |
| results/predictions.csv、test_forecasts.csv | 原始 FB 与梯度分数、开发集校准后冻结的 A 预测 |
| results/observed_dev.csv、observed_test.csv | 原生 AdamW 重训终点和配对效应，未按结果筛选 |
| results/extra_*.csv、swap_*.csv | B 的两个实验、A 的交换实验及开发组交换实验。开发组交换用于额外实验的校准 |
| results/paired_intervals.csv | FB 对照各基线的配对 MAE 差，负值表示 FB 误差较小 |
| results/channels.csv、native_signs.csv | 树分量与训练余项、原始未校准相似度的方向检验 |
| results/checks_extended_*.csv、full_model_replay.csv | 4 档独立终点中心差分及完整模型重放 |
| results/acquisition.csv、exact_summary.csv、exact_choice.csv | 自身读出，以及 16 个完整徽记中的联合概率第一名是否正确 |
| results/true_label_relations.csv | 只用事实实际指定答案的分组比较 |
| results/all_candidate_contrasts.npz | 原始及改写问法的全部候选诊断。键为组名加 bal，轴按种子、来源、四种读出、目标、16 个候选排列 |
| results/context_contrasts.csv、matched_summary.csv | 候选配平后按来源匹配的强度比较与区间 |
| results/paired_geometry.csv、mechanism_*.csv | 训练前末层特征差与目标敏感度的探索性相关 |
| features/*.safetensors | 冻结模型的原始边界特征、受限头及语义编码，用于离线重训和检查 |
| results/*adapters*.safetensors | 各组、两种子、完整扰动下 16 步两臂 LoRA 因子 |
| SHA256SUMS.txt | 交付清单和文件校验值 |

## 读数约定

- test 为留出 A，new 为留出 B，dev 为开发组。bal=0 是单来源，bal=1 是等词频交换。raw 是原始响应，adjusted 是原始响应减去同一答案在六个无关问题上的响应均值。所有单位都是每个词的平均 logit 差，等价于自然对数优势差。按行求 MAE 后才汇总，不把两个种子先平均。
- y = 条件终点 − 中性终点。正号表示目标正确词相对另外三个候选的得分增加。magnitude_mae 衡量绝对幅度的误差，mae 衡量有符号响应的误差。gain = 1 − mae/zero。hit 为严格同号率，零预测不计方向。数据中的空格表示该模型在对应协议下未定义的列。
- 每次单来源训练只包含来源的两种问法。每个目标有另外两种问法，知识梯度使用第三种独立问法。测量时已知真实答案并可计算中性参考梯度。“未见”指未用作校准，且测量词句和其他目标的事实未被来源训练监督。没有假设底座从未见过相同的城镇拼写。
- 语义模型输入事实陈述或仅问题描述。知识梯度余弦是两个独立事实读出在初始化的梯度余弦，数据梯度余弦是目标读出梯度与负的条件减中性损失梯度的余弦。LoRA 初始化时 B=0，故 A 的梯度恒为零，初始余弦只需对 B 求。带 _ols 的值只按开发组非对角数据拟合截距和斜率，按种子、步数、剂量、读出及协议分开拟合。
- 有限 FB 沿整个轨迹通过 AdamW 自动求导。第一步 A 仅有精确权重衰减，避免对恒为零的二阶矩求平方根导数。其他步骤未平滑或修改优化器。预测具体通过任意线性组合的读出求叶影响，再对组合系数求导，一次得到所有目标。原生优化器重训与图内更新相互独立，使用同一冻结边界特征。代码保留主试验两档差分误差，并在其过大后追加两个更小步长。
- A 的原始预测在任何条件终点之前封存，开发组训练后再封存尺度校准结果。主试验完成后追加 B 和等词频交换。先运行全新 B 的两种条件，再回到 A 重复交换。地标改写、候选配平、内部特征相关和精确选择率均为补充诊断。哈希用作本机版本记录，没有外部时间戳认证。
- 交换训练中的无关邮局按来源城镇索引固定。N 臂和 C 臂交换同样两套叶概率，配对后的平均分布精确相同。交换不会单独识别来源与邮局两个贡献。真正答案的 992 个跨事实对是每个种子的主分析。候选配平另把每一目标的 16 个候选答案全部读出，逐一扣同答案背景后取绝对值再平均，它们没有被计作新的独立真事实。
- 追加的内部特征分析用激活而非梯度。末层降维投影输入的来源差为来源减邮局，目标差为目标减六个无关问题，各先平均两问法。沿第一词和四种可能的次词前缀分别取上述差向量的内积绝对值，权重依次为 1/2 与四个 1/8。固定来源对 31 个目标排序，不使用目标的训练结果校准。相似度相关只支持关联。每组类别数有限，地标改写不保证语义等价。
- 区间按来源重采样，固定两个种子和所有目标。没有独立重采样目标、模型和模板，不能将 1,984 行当成完全独立实验。单来源只在一个模型的一处低秩更新上测量，两词受限预测不能推断开放域知识掌握。

## 离线复核

本次在 Apple 芯片 CPU 上使用 Python 3.10.20。先用交付副本验证。已有完整结果可直接读取，不需要 GPU 或外部服务。

```bash
python -m pip install -r requirements.txt
python verify.py
```

在解压出的工作副本内按顺序运行下列命令会重新生成本地结果。使用内附冻结特征时，不需要重新下载权重。若换平台，预期浮点末位可能变化。

```bash
export WS="$PWD/features"
python design.py
python predict.py
python endpoints.py dev
python calibrate.py
python endpoints.py test
python extra_fd.py
python design_extra.py
python followup.py
python replicate_swap.py
python matched.py
python mechanism.py
python accuracy.py
python analyze.py
python verify.py
```

## 可选的全模型回放与缓存重建

底座来源为 [Qwen2.5-0.5B-Instruct 固定快照](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 和 [all-MiniLM-L6-v2 固定快照](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)。约 1.08 GB 的完整底座权重未打入交付包。本机已有校验通过的权重，位于与 outputs 同级的 work/lm_coupling_20261214。prepare_weights.py 可在其他机器获取相同快照并核对 SHA-256。独立全模型回放使用存档中的适配器，抽查两个来源和所有目标。

```bash
export WS="$PWD/features"
python prepare_weights.py
python validate_model.py
```

如需从头重建边界特征，在工作副本内的 prepare_weights.py 之后运行 cache.py、cache_extra.py、cache_alias.py，再执行离线步骤。归档中保存了原始输入与输出哈希。更新后请分别保留两个版本。report.py 根据数值表生成 HTML，静态文字描述仅针对本次已存档的实验。PDF 为 Chrome 的 A4 无页眉页脚打印版本。
