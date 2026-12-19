# 复核步骤与材料范围

2026 年 12 月 18 日。相对路径均以项目的 work/acl_kv_20261215 为工作目录。CPU 重算使用 Python 3.10.20 和 NumPy 2.2.6。每个脚本对本地文件执行读取、统计与完整性校验，重算表写到 outputs/ACL_KV_20261215/formal/attribution。归档不含模型权重和基准图片。建议解压到空白的同构目录，避免覆盖原始文件。

```bash
# 从一个空的工作目录启动。SOURCE 指向原项目 outputs/ACL_KV_20261215/formal
mkdir -p work/acl_kv_20261215 outputs/ACL_KV_20261215/formal
(cd "$SOURCE" && shasum -a 256 -c attribution_raw.sha)
# OpenVLA 胜者审计使用原有首帧包，其他复核无需这两个文件
ln -s "$SOURCE/first_frame.zip" "$SOURCE/first_frame.sha" outputs/ACL_KV_20261215/formal/
cd work/acl_kv_20261215
unzip -q "$SOURCE/attribution_raw.zip"
shasum -a 256 -c files.sha > /dev/null
PYTHON=python3 bash formal/replay18.sh
```

- first_frame.zip 的 SHA-256 为 c047b7ef404ad1c27dc8c13d431bd9b414a5581553f605e672422859fdfc691a。winner18.py 先核对原归档及输入哈希。无需重跑机器人。fail160.py 和 view_trace18.py 使用开发图记录。
- formal/transfer18/trace 存放本轮原始输出。audit18.py 复算开发与 240 张筛选，final18.py 复算冻结确认，single_stats18.py 复算后续 160 张开发图重复计时。三次记录分别对应 held.sha、final.sha 与 single.sha。SHA-256 用于一致性核验，不能作为第三方时间戳。
- 旧开发集只生成一个 token，新计时程序逐次同题检查两种补偿编码的 K、V 张量完全相同、存储量相同、完整生成相同，并另核对旧开发记录的首 token。开发集计时不能替代冻结确认的计时。
- witness18.py 和 matched18.py 生成两套不含标签的输入及独立答案表。behavior18.py 和 twogoals.py 只接收输入。matched.sha 对应第二轮，重放从已保存响应计分。bridge18.py 重算第一轮及学习更新的六个种子，只依赖 update_seeds.csv 的 24 个标量和原文件摘要。可选 --extract 在拥有原始研究目录时重新提取。
- 华为云两张 A100，GPU 程序在 formal/transfer18 下使用 Python 3.12、Torch 2.14.1+cu130、Transformers 5.8.1，依赖本机模型和数据目录。模型为 Qwen3-VL-4B-Instruct。ScienceQA-IMG 验证数据源与文件信息见 science.json。OScaR-KV-Quant 使用提交 d2109f573da841151355976b66b06dade991388b，其 kv_cache_compression/quarot_utils.py 的 SHA-256 为 d4678d7a9c9fb6a7d254b84e27f05be884fe15621eda2db24f6489f58b54a8bc。CATR 为独立适配。
- GPU 侧原始流程为 trace18.py 的 os、cat 两条干预，trial18.py 的 dev 与 held，confirm18.py 的 plan 和分卡 0、1，最后为 single18.py 的分卡 0、1。配套 freeze18.py、输入分组、计划、逐图答案与计时均保留。单独运行 GPU 程序前需自行准备依赖，在新目录分离已有输出。原始素材由正式研究档案保存，不能把 CPU 复算等同独立复现模型。
- 本目录 SHA256SUMS.txt 针对可交付报告与数据表。原始压缩文件另有 attribution_raw.sha。报告中的本机稿件引用用于作者内部阅读。
