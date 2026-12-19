# 华为云 DROID 100 素材

只做数据获取、解包和完整性检查。未运行模型，未依据指令、视觉或成败筛选。官方 1.0.0 的 train 名称沿自公开 TFDS 分片，不代表本研究训练集。数据来源为 [DROID 官方使用说明](https://github.com/droid-dataset/droid/blob/main/docs/the-droid-dataset.md) 和 [论文](https://arxiv.org/abs/2403.12945)，下载地址 https://storage.googleapis.com/gresearch/robotics/droid_100/1.0.0/ 。独立众包描述同一演示，单条可用指令数需检查。原始数据未提供同一检查点的多动作反事实结局。原始标注不可一概视为严格同义指令或失败纠正指令。

## 结构

- gcs.json 保存 GCS 文件列表、版本、长度及官方 MD5。raw/ 下 31 个分片按 00000 到 00030、分片内顺序从零编号。依次产生 0 至 99 的固定 id，无任何重排。
- index.jsonl 每个记录一行。id、shard、record、frames 分别是全局编号、分片号、片内编号、帧数。instructions 按官方三个字段顺序保留首步原字符串。constant 指三条字符串各自在全轨迹是否不变，若发生变化，另存 language_by_step.json。没有猜测、补写或翻译空标注。source_sha256 为原始 Example 字节摘要。file_path_sha256 和 recording_sha256 仅为原始路径字段的摘要，均不允许作为模型输入。
- episodes/000/episode.json 与对应索引行相同。episodes/000/000000.jpg 开始为 exterior_image_1_left 原始 JPEG 字节，帧号从 0 起，未重采样、翻转或重编码。
- episodes/000/signals.npz 存原始帧号 frame_index、实测 gripper_position、joint_position、cartesian_position，控制量 gripper_action、joint_action、cartesian_action、gripper_velocity、joint_velocity 以及原 action 向量。没有真实绝对时间字段，未插值。本数据不输出奖励、任务结果或身份路径供策略使用。观测与动作均为原文件序列，每步按文件原序对齐。数值根据实际 TFRecord FloatList 保留单精度。
- SHA256SUMS 与 RAW_SHA256SUMS 分别校验程序、索引和原始文件。每条轨迹的 sha256.txt 记录本地图片和信号文件摘要，由 index.jsonl 的 data_sha256 关联。

## 复核

在该目录使用原配 Python 3，依赖已安装的 NumPy、Pillow、google.protobuf 和 crcmod，无需 TensorFlow 或 GPU。fetch.py 校验 GCS 对象长度及 MD5。prefetch.py、resume.py 是慢连接加速辅助程序，均校验 GCS 的 MD5。extract.py 逐条校验 TFRecord 头和内容的掩码 CRC32C，解码 TensorFlow Example 成原始数组和文件。verify.py 逐一重新检查 GCS 长度、摘要与记录顺序，对照源文件检查每帧 JPEG、各项信号和全部文字。

复核现有数据只需以下命令。
    
    python3 -B verify.py
    sha256sum -c SHA256SUMS
    sha256sum -c RAW_SHA256SUMS

复现时在空目录复制脚本和 gcs.json，依次执行 fetch.py、extract.py、verify.py。
