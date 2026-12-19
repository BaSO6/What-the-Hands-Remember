# 第三模型的固定读出

[OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF/tree/3f301ffcf3dcbb47893afae6650ea3e78d96fb6d) 使用官方 Hugging Face 格式，许可证为 Apache-2.0。多模态架构是 InternVL，文本配置指向 Qwen3-1.7B。该实验增加了一个视觉语言模型，但不构成三个独立语言模型家族的比较。

[metadata.json](metadata.json) 保存官方仓库的公开版本信息、文件长度和摘要。云端使用 hf-mirror.com 下载同一提交，按官方公开元数据核验 13 个模型与处理器文件，共 4,712,678,394 字节。模型本体未打包。权重文件 SHA-256 为 `9e09cca4a2aab6cb95f42c5c57f9f6907298851adec0c68a60519e03bf89ee40`。框架采用云端原生 Transformers，关闭远程模型代码，离线读取本地目录。

在此目录使用原华为云环境复查。默认模型目录在项目工作区的 models 下。可设置 INTERNVL_DIR 指向其他已下载的目录。

```bash
export INTERNVL_DIR="$HOME/work/hands_20261218/models/InternVL3_5-2B-HF"
CHECK_ONLY=1 "$PY" -B fetch.py "$INTERNVL_DIR"
CUDA_VISIBLE_DEVICES="" "$PY" -B third_model.py
```

在空目录重建时，先运行 `"$PY" -B fetch.py "$INTERNVL_DIR"`。文件会分块下载，完整校验后拼装，临时空间需留至少 10 GB。

## 读出约定

- 批量接口 `third_model.get_interleaved(batch)`。每一项是 `(images, labels, question)`，其中图片顺序与短标签一一对应。以用户消息发给模型，按原生模板把每个标签原样插在其对应的图像前面，结尾接问题。按输入顺序返回一列 `([logit_1, logit_2], raw)`。
- 每张 RGB 图直接缩放为 448×448，不进行多块裁剪。处理器参数为 crop_to_patches=False、max_patches=1，编码后检查每幅图恰占一块、256 个视觉 token。不同图片张数可以共用一个批次，文本左侧填充。
- 模型冻结，bfloat16 前向，读取最后一处预测的完整词表 logits。raw 是不受限的贪心首 token 解码，保留空白和特殊符号。正式二选一读出另取选项的最高有效单 token logits。分词器把数字 1、2 编为 16、17，前导空格形式则分别是 [220,16] 和 [220,17]，没有额外的带空格单 token。两个读出的目的分别为检查格式和判断偏好。
- 另提供 `get_scores(images,text)`。独立备选函数 `get_scores_with_space(images,text)` 计算带空格与不带空格两条路径的最大字符串对数概率，不能与单 token logits 混用。CPU 的 `third_model.py` 自检只测试预处理；显式加 `--forward` 测试模型前向。内部自检使用的纯色图不计入正式实验。

## 本次加载验证

[check.json](check.json) 记录 [verify_model.py](verify_model.py) 的 CPU 校验。PyTorch 2.14.0 与 Transformers 5.27.1 共加载 753 项权重，缺失、额外与形状不匹配项均为 0。模型配置标记输入词嵌入与输出层共享，但官方权重存有两组不同数值。加载器发出提示并分别保留二者，本实验沿用该默认行为。批次中含八条样例、20 张图，逐条检查图像 token 数和交错模板。此步骤仅做加载和输入验收，未计算任务成绩。

[fetch.log](fetch.log) 记录最终续传和官方摘要核对。可用 `"$PY" -B verify_model.py` 离线复核。
