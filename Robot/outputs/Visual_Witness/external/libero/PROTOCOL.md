# LIBERO Spatial 外部顺序核验的固定抽样

- 使用官方库 yifengzhu-hf/LIBERO-datasets 的 f13aa24a3da8c43c7225569f28c562979fa0e35a 版本，libero_spatial 中 10 个 HDF5 按文件名字典序分配任务号 0 至 9。
- 固定取各任务 demo_0 至 demo_19，无筛选。样本编号为任务号乘 20 加演示号。取 agentview_rgb 中零基索引 T//4 与 3*T//4 两帧。另取同任务 demo_20 至 demo_39 的中点作为干扰帧，与原演示逐个对应。共 200 组三帧。
- 所有图像来自 OpenGL 约定，仅将行顺序翻转。每张 PNG 保持 128 × 128、8 位 RGB。a、b 表示同条演示前后两帧，x 表示其他演示中点。文件名、时间和示范编号不得当作模型输入。自然指令逐字读取 problem_info 的 language_instruction。
- 这是模拟器中的官方人类示范，不提供真实机器人硬件或在线任务成绩。第三帧是同任务中另一次独立示范的中间状态，不保证视觉上毫无关联。
