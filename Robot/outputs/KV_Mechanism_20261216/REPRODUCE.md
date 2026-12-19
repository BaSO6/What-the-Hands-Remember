# 复算指南

解压后在 KV_Mechanism_20261216 目录运行。压缩包保留了相邻目录结构，含 G10 的 72 张概率表、72 份回放轨迹和第三批逐状态表。图像、掩码、干预结果、逐组预测、完整处理方案和原始脚本都在本目录内。离线复算不需要 GPU 或模型权重。

使用 Python 3.10、NumPy 1.26.4、SciPy 1.13.1。图表用 Matplotlib 3.10.7。主要输出路径为 results。

```sh
shasum -a 256 -c plan.sha256
shasum -a 256 -c locked.sha256
shasum -a 256 -c dose.sha256
python src/branch.py
python src/verify_old.py
python src/audit.py
python src/summarize.py
python src/dose_summary.py
python src/check_groups.py
python src/figures.py
python src/main_figure.py
```

- branch.py 是离树归并的主复算，exit.csv 每行一个状态，exit.json 含分组区间和去任务分析。audit.py 提供保留叶内归一化的替代口径，结果为 g10.csv 和 audit.json。
- scenes/manifest.json 记录所有新样本、指令、目标、位置、排除和图像校验。每份 npz 包含两个输入、两张分割图、平移前后 qpos 和仿真状态。复用这些图像即可，不必重新安装 LIBERO。重新生成仿真场景依赖 Robot 原工作区的 G10 模拟器、LIBERO 资产和 TensorFlow 图像流程。
- results/pairs 逐状态存储两组正负扰动的结果，以及双向移植的 KL、TV、范数和动作样本。results/pred 与 measure 的文件名在初态编号后加 0 或 1 标识原图和移动图。两阶段使用独立随机数。results/dose 为看到主要结果后追加的等幅对照。各 .json 汇总均有对应脚本。
- GPU 运行采用 torch 2.4.1+cu121、transformers 4.40.1、timm 0.9.10 和单张 A100 80GB。版本清单见 logs/env.txt。若从模型重跑，在独立目录准备 data/vla，将 model 下配置和 meta/openvla.blob.json 对应的四个权重放入。核验这些文件时使用 python fetch.py vla 2。移走新副本中 results 下已有的 pairs、pred、measure、dose 四个生成目录，依次执行 python src/intervene.py、python src/protect.py、python src/dose.py，再用上面的统计命令。保留原记录以便对照。运行器按文件跳过已完成的样本。run.sh、shared.sh、dose.sh 为 Zenith 上的特定调度记录，含本次工作区路径和依赖关系。
- 首次预检拦住了嵌套语言模型自动选择的 SDPA。正式版显式使用同参数的 LlamaAttention 以便读取注意力并核验。第一次生成场景时对非平移坐标要求逐位相等，MuJoCo 归一化导致约机器精度的差异，生成正式场景前将容差设为 1e-12。未根据模型行为更换状态。
