# Action Geometry 复现说明

[中文报告](REPORT_ZH.md) 汇总现有数据、数值复核与下一步原生实验。所有结果仅使用 DEV 40 世界。旧冻结归档、策略文件和盲测未修改。压缩包内含逐条命令、物理输出、明细、汇总、程序及公共依赖清单。不含原始 E1 归档、预训练权重、Python 虚拟环境和 LIBERO 资产。

## 只复核现有输出

在本目录执行。重算汇总只需要 NumPy 和 SciPy。完整测试另需 PyTorch 和 Transformers 4.40.1。缺少可选依赖时相应测试会跳过。下列本机相对路径假设本目录为 `Robot/outputs/ActionGeometry`。输出参数指向新目录。

```bash
shasum -a 256 -c SHA256SUMS
SIM=../../work/action_sim/.venv/bin/python
LM=../../work/geometry_lm/bin/python
"$SIM" -B interactions.py data physics ../../work/recomputed_geometry
cmp results/summary.json ../../work/recomputed_geometry/summary.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$LM" -B -m unittest discover -s . -v
```

本机核验通过 11 项测试。小型随机 Llama 使用 PyTorch 2.12.0、Transformers 4.40.1、CPU、FP32 和 SDPA。测试包含改变首个 token 后沿新前缀的概率，与整段前向之差 < 10⁻⁶，单层 K、V 的方向导数与中心差分绝对差均 < 10⁻⁵。测试用例见 `test_llama.py`。同一版本 Transformers 不保证与 E1 的 BF16 CUDA 行为一致。

## 从 E1 归档重做单步仿真

```bash
E1=../../work/e1
LIBERO=../../work/action_sim
OUT=../../work/action_reproduction
SIM="$LIBERO/.venv/bin/python"
"$SIM" -B "$LIBERO/fetch_libero.py" --offline
"$SIM" -B audit.py "$E1" "$OUT/data"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$SIM" -B simulate.py "$E1" "$OUT/data" "$LIBERO" "$OUT/physics"
"$SIM" -B interactions.py "$OUT/data" "$OUT/physics" "$OUT/results"
"$SIM" -B mug.py "$E1" "$LIBERO" "$OUT/physics" "$OUT/results/mug.csv"
```

初次审计用 NumPy 2.2.6，第二次用 1.26.4，命令、四格清单逐字节一致，三个数值 CSV 对应单元最大绝对差低于 3×10⁻¹⁸。审计核验旧 E1 清单和所用文件哈希。仿真另查各世界任务、初始状态和日志哈希。本次分三个进程运行 `simulate.py`，分别加 `--stride 3 --start 0`、`--stride 3 --start 1`、`--stride 3 --start 2`，单进程默认覆盖所有世界。图可由 `plot.py` 读取本目录 `results/mug.csv` 重新生成，使用 macOS 华文黑体或 Noto Sans CJK SC，将覆盖本目录 `mug.png`。

**其他机器。** 可用以下命令建立独立 CPU 环境，准备公共副本后将上面的 LIBERO 变量指向 `repro`，SIM 指向新解释器，E1 指向带 `raw/` 和 `SHA256SUMS.txt` 的原始目录。此次使用 macOS arm64、Python 3.10.20，在独立环境中复用了 grid 的部分通用依赖，以下是迁移命令，未在其他平台测试。首次准备公共子集约 229 MB。清单记录 320 个文件及其 SHA-256。

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python numpy==1.26.4 scipy==1.13.1 mujoco==2.3.7 numba==0.65.1 llvmlite==0.47.0 PyYAML==6.0.3 matplotlib==3.10.9 requests==2.34.2 pillow==12.2.0 opencv-python-headless==4.10.0.84 gym==0.26.2 gym-notices==0.1.0 cloudpickle==3.1.2 easydict==1.15 termcolor==3.3.0 future==1.0.0 glfw==2.10.0 PyOpenGL==3.1.10
uv pip install --python .venv/bin/python --no-deps robosuite==1.4.0 bddl==3.6.0
.venv/bin/python -B repro/fetch_libero.py
```

## 读表与概率接口

- `data/commands.jsonl` 中的 id 是世界名及该世界内的命令序号。token_ids 给一条可解码的代表序列。action 才是传给环境的命令。时刻为原日志零基 tick。
- `data/tables.csv` 中 c00、c01、c10、c11 依次是原命令、只改 j、只改 i、两项都改。bins 指连续控制分量改动的离散档数，g 始终表示翻转夹爪。di、dj 是实际命令差。
- `physics/*.json` 含九条控制误差、取最近档的对照、拍末本体与手指接触对象。cold 表示将求解器热启动向量清零。存档 E1 未提供精确热启动量。
- `results/interactions.csv` 中 pos、rot、finger 是位置、姿态和手指四格交互的向量范数，单位分别为 m、rad、m。后缀 _0 等为向量分量。ratio 分母是两个单变动相对原点的响应范数之和。above_4err 是与相应控制最大误差四倍的量级比较，不能替代置信区间。touch_bits 按上述顺序记录二值事件，读取时保留前导零。touch_mix 是带符号的四格差。state_1e10=1 表示误差 ≤ 10⁻¹⁰，local_ok=1 表示通过报告定义的较宽容差。
- `results/mug.csv` 是独立的事后时间和幅度复核。首拍使用候选命令，随后四拍回放基线命令。每行对应瞬时观测。left_mug 只包括左指与指定瓷杯，不能等同于主表 touch_bits 所用的任一手指接触。
- `prefix_scores.capture_prefill(lm, predict)` 捕获单样本、无填充的完整预填充缓存。lm 是冻结的 policy.model.language_model，predict 是返回 E1 字典的无参回调。只支持旧式元组 KV。旧协议仅存两层的末步快照，无法直接作为输入。应在 inference_mode 外调用。原生模型上线前需独立对照图像、任务、token、动作、原始 logits、缓存和位置，且验证挂接不改变预测。
- `bridge.link_table` 对同一个 K 或 V 方向计算四个命令事件的得分、投影和有限差分。只合并全部七个 token 均在 31744–31999 的路径，分母保留完整词表。没有合并可能被宽松解码器裁剪到同一动作的带外序列。该接口没有自动访问 GPU 或权重。只有在检查输入与状态一致后，才能把概率和物理表连接起来。
- `four_cell.project_four_cell` 也可独立使用。四格必须来自同一状态下四个互斥且有正概率的事件。使用绝对对数概率和关于同一方向的对数概率导数。切勿把外部 GRU 的评分传入。完整公式与限制见报告第 3 节。
