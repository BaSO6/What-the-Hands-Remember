# 复核三杯主动观测实验

[中文报告](README_ZH.md) · [案例回放](inspect.html) · [首组协议](PROTOCOL.md) · [追加组协议](extension/PROTOCOL.md)

## 1　从封存的模型输出复算

从解压后的 Active_Recall 目录执行。已经验证的本地组合为 Python 3.10.20、NumPy 1.26.4、SciPy 1.13.1。复算不需要联网、模型权重、GPU 或 MuJoCo。请启用 Python 断言。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 scipy==1.13.1
PYTHON=.venv/bin/python bash verify.sh --fast
```

工作区也可直接复用现成环境，执行下列命令做含轨迹的复核。

```bash
PYTHON=../../work/action_sim/.venv/bin/python bash verify.sh
```

- 轻量包包含预先写定的记忆、模型打分、开发集计数、物理传感与终点表、固定策略、评分、控制器、日志。根目录 SHA256SUMS.txt 只列出包内文件，可在解压后执行 shasum -a 256 -c SHA256SUMS.txt。二级目录的哈希清单还指向本地原始档案。
- 约 2.7 GiB 的逐帧轨迹留在工作区 phys/data 与 extension/phys/data。快速模式核验两组观测表和终点表摘要。若原始档案存在，普通模式还从每条轨迹重新判定物理成败。若不存在则明确显示 Trace reconstruction skipped。完整复核记录见 [release_check.log](logs/release_check.log)。
- 检查会还原两组历史、复算开发先验、比对策略与锁文件、从旧语料复拟合规则校准、用封存参数复算动作与路径、验证传感器回调、交叉重抽和消融、枚举信息上限。比较平台间的汇总结果时允许绝对误差小于 1e-10。离散轨迹索引与动作均精确比对。裕度实验置信区间的一个端点跨平台出现末位舍入差，物理分类相同。
- 指令拟合仅复用旧面板的语言标签。第一组的测试语句在追加组中成为校准训练的一部分。不要把两组当作同一方法的独立重复合并。重建模型调用或重新生成仿真需要另外准备原云端资产。历史启动脚本依赖原目录，直接运行可能写入结果，不属于离线复核步骤。
- [phys/README_ZH.md](phys/README_ZH.md) 和 [extension/phys/README_ZH.md](extension/phys/README_ZH.md) 描述仿真版本、判定、独立逆序复演与轨迹格式。旧研究和课程讲义留在原目录，部分历史引用只在原工作区可用。

## 2　代码与数据

| 检查对象 | 路径 |
|---|---|
| 11 位内容、双字节编码 | run/seal.py，results/history.bin，extension/history.bin |
| 旧开发样本、位置先验 | run/environment.py，tables/dev_counts.json |
| 强提示和轮换标签 | run/reader.py，run/prompt.py，run/bank.py |
| 原始打分 | results 与 extension 的 gemma、qwen 子目录内 JSONL |
| 开分前决策摘要 | results/frozen.json，extension/lock.json |
| 规则校准 | run/refit.py，extension/training，extension/fitted.json，run/verify_fit.py |
| Witness 停止与归因 | run/policies.py，run/strict.py，run/same.py |
| 预算规划与交叉抽样 | run/explan.py，run/exscore.py，extension/score.csv，extension/report.json |
| 事后上界与分解 | run/bound.py，run/dual.py，extension/oracle.json |
| 校准与推理成本 | extension/supplement.json，logs/active_*.log，logs/extra_*.log |
| 选测指标的受控实验 | geometry/README_ZH.md，margin/README_ZH.md |
| 跨平台核验 | logs/cpu，logs/same_huawei.log，logs/bounds_huawei.log，run/check_platform.py |

每个模型本轮的打分共 6,896 个批内输入，包含正式算法、提示比较和消融。每条指令的规则读出使用 24 个角色问题。相同文本及相同候选表下的输出会缓存复用。动作决策依赖各候选首 token 的分数，见 run/bank.py。通用引擎环境日志中关于默认 L/R 生成的描述不适用于本实验。冷启动语言代价、额外开发校准和线上局部读取次数不能相加或等同。

## 3　两种实际决策接口

从该目录以 PYTHONPATH=run:base 启动 Python。两种模式都有 run(memory, command, task, model, logits, ask) 接口。模型和环境只需提供两个回调。保守策略见 [strict.py](run/strict.py)，预算策略见 [controller.py](run/controller.py)。

- memory 是 seal.encode(history) 产生的两个字节。每条历史必须有三个不同槽位，绝对偏移与最小三维距离的排序均无并列。
- command 是后到的自然语言，task 取 retry、backup、guard、pair 之一，model 取 gemma 或 qwen。四种执行要求是结构化输入。模型没有看到当前图像、是否变化的标记或真值规则编号。
- logits(text) 依次返回 A、B、C、D 的未归一化下一 token 分数。每个字母取带前导空格和不带空格两种候选中较大的分数。
- ask(slot) 只在请求时返回单杯正负号，取值为整数 −1、+1。槽位从 0 开始。返回值中 slot、step_mm、reads 分别指最终杯子、横向修正和实际观测记录。
- strict.run 保持当前最可能程序在所有剩余候选世界的动作一致性。controller.run 允许付出错误风险来减少读取。estimated_probability 表示模型估计的动作匹配概率，不是仿真抓取成功的保证。二者都假定先验覆盖真实情况，部署时若出现新扰动需要重新标定或增加额外观测。仅根据已知候选的一致性无法检测所有分布变化。

[inspect.html](inspect.html) 可离线打开。每个模型各抽取六类、每类八条，刻意保留稀有失败和收益案例，不能用页面中的频数估计总体成功率。重建该页用 PYTHONPATH=run:base python -B run/cases.py。可选图表生成脚本 run/plot.py 需要 Matplotlib 与由 CJK_FONT 指定的字体路径。
