# 官方补充文字匹配核查

[DROID 项目主页](https://droid-dataset.github.io/) 2024 年 12 月发布的更新链接直接指向 [KarlP/droid](https://huggingface.co/KarlP/droid)。[论文](https://arxiv.org/abs/2403.12945) 说明不同众包人员为每段演示提供最多三条指令。此处固定到 [提交 bcb840c3b496533e0adf548a54b51f2f00057837](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837)，语言文件和路径映射均通过 Hugging Face 存储对象 SHA-256 校验。原始文件名与字节保持在 aux/。这些是原始任务描述，不一定严格语义等价，作者身份和同义性未逐条核验。

extra.py 独立从每个源 Example 的 file_path 及 recording_folderpath 恢复对应的演示目录。要求两者父目录完全一致。仅移除存储挂载点前缀及 trajectory.h5 或 recordings/MP4 后缀，保留实验室、结果分区、日期和完整时刻目录四个字段，大小写与标点不变，按 episode_id_to_path.json 精确匹配。路径只允许唯一 ID，且该 ID 必须在 droid_language_annotations.json 有三条非空原文。无匹配时保留空列表。过程不按时间近似匹配，不按文本相似性匹配，不修改或生成指令，不改动 index.jsonl。

extra.jsonl 有 100 行，id 从 0 至 99，其中 58 条精确匹配到三条标注（47 条含三种不同文本，9 条含两种，2 条只含一种）。其中 25 条的原始分片没有非空文字。其余 33 条中原有非空文字均能在补充原文中逐字找到。extra_audit.jsonl 仅保存散列、状态和技术计数。其余 42 条中，22 条对应唯一映射但补充文件无此 ID，20 条无路径映射。通过 metadata_check.py 和 unmapped_check.py 查询官方 GCS 1.0.1 同路径元数据，前 22 条的 ID 均与映射一致，后 20 条未检出相同路径的元数据。未引入推测 ID。

在本目录以 python3 -B extra.py 可对既有 extra.jsonl 进行只读逐行验证。SHA256SUMS.extra 校验全部补充文件。云主机无法直接访问 Hugging Face，故通过本机按锁定提交读取公开文件并流式转发到云端。未使用任何语言模型生成或补全。
