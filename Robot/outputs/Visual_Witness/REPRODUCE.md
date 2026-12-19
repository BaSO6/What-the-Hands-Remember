# 离线复核

[主报告](README_ZH.md)　·　[语言检验](external/README_ZH.md)　·　[双回合回放](witness.html)　·　[脚本](verify.sh)

在 Visual_Witness 根目录运行。已验证的本地环境为 Python 3.10.20、NumPy 1.26.4、SciPy 1.13.1、Pillow 12.2.0。不要关闭 Python 断言。以下安装只在缺少依赖时需要。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 scipy==1.13.1 pillow==12.2.0
PYTHON=.venv/bin/python bash verify.sh
```

轻量包在根目录有 SHA256SUMS.txt，可执行 shasum -a 256 -c SHA256SUMS.txt。各物理子目录自带清单还涉及本地原始轨迹。只复算评分和策略不需要 GPU。轻量包包含模型原始输出、候选得分、终点与传感表、冻结策略、真实流式回放记录和证明。原始分支轨迹、海量图片与模型权重未打包。交互页内嵌 47 张指定仿真帧。

本机工作区可额外从逐帧轨迹及 JPEG 重建判定并核验公开测试的输入摘要。

```bash
PYTHON=../../work/action_sim/.venv/bin/python bash verify.sh --full
node run/test_demo.cjs
```

| 范围 | 输入与结果 |
|---|---|
| 两批仿真 | phys/data 与 stream/phys/data、对应 public.jsonl、bank.lock、endpoints.npy |
| 渲染和视觉 | run/rgb.py、run/render.py、rgb/、stream/rgb/、run/perception.py、results/vision.npz |
| 指令与决策 | tables/memory.bin、tables/questions.json、run/language.py、run/commit.py、decision.lock |
| 单回合 | results/outcome.json、certificate/、logs/check_full.log |
| 在线估计 | stream/active.py、stream/environment.py、stream/method.lock、stream/results/ |
| 同历史强提示 | matched/ 下的 1,536 个提示每模型、原始评分和 report.json |
| 独立证书 | stream_cert/verify.py、moments.py、crosscheck.py、stream/update_witness.py |
| 外部图片 | external/ 下的抽取脚本、固定分组、原始首词和分数、analysis.csv |
| 第二批照片 | external/confirm/ 下的抽取脚本、锁、分数组和 results.json |

**独立性。** 新仿真共两批各 256 个初态，旧库只提供冻结技能和语言校准。第一批前 48 个开发场景拟合模板，后 16 个检查，再在 192 个留出场景上验证。第二批全 256 个新场景按不同序列复用。在线估计器的 392 项权重另计 3,136 字节 float64，不含共享字典、模型与临时数组。六个矩是优化当前观测树的内部参数，实际估计器保留完整权重，未声称每个机器人仅用 2 字节存下全部历史经验。

**真实图片。** 初次公开核查有 200 个独立 LIBERO 主演示和 200 个配对干扰演示，另有 120 组三张互异照片。二次编号核验使用未出现过的另 120 组三张照片。原始 JPEG/PNG 留在本地。抽样依据、来源、版本和摘要在 external 下的 source.json、meta.json 和协议内。恢复 Flickr8k 原图需按 external/flickr/source.json 取指定测试分片，另装 PyArrow。调用 external/flickr.py 和 external/confirm/generate.py，参数为同一测试分片路径。LIBERO 来自官方演示 HDF5，见 external/libero/extract.py。输出为对公开数据的专门改造，不能当作官方榜单分数。

**数值检查。** 离散动作、策略与两批传感器读出逐项核对。汇总浮点结果允许 1e−9 以内的平台差异。连续试验的每个模型有 96 条流 × 256 轮 × 12 种方法。估计器只能读取所请求视角的观测。完整 16 种后续路径仅用于分析期望成本和信息下界。方案选择后，物理终局列只对实际目标评分。语言读出冻结，数字首词偏好与自然首词分开。日志记录时间使用执行环境时钟。

**重跑推理。** 云端使用既有华为云环境的两张 A100 80 GB。模型和环境不是压缩包的一部分。启动脚本包含原云目录约定，供检查使用。按原结构新建空结果目录方可重跑生成步骤，以免覆盖封存数据。离线复算从首次模型输出开始，不声称从头重训模型或复现原环境的浮点级 GPU 结果。
