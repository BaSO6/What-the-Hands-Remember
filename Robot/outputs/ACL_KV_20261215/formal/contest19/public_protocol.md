# Qwen3-VL-4B 公开比较能说明什么

2026 年 12 月 18 日。只核对原论文、公开代码与配置，未查看本轮测试输出。

**优先级**　先在 ScienceQA-IMG 的完整 test 上比较同一实现环境下的逐题配对结果。另用原版 OCRBench 对齐 OScaR 论文的模型与分组。若目标是超过 CATR 论文的综合成绩，还需要它的五个任务、相同评分和统一计费。一项首答案 KL 胜出不能替代这些比较。

## OScaR 的公开目标

[论文表 6](https://arxiv.org/pdf/2605.19660#page=26)与[作者仓库结果](https://github.com/ZunhaiSu/OScaR-KV-Quant/tree/d2109f573da841151355976b66b06dade991388b#multi-modal-llms-ocrbench)在 Qwen3-VL-4B-Instruct 上报告 16 位基准 852/1,000，OScaR 838/1,000。该表的 OScaR 为 INT2、分组 128。应使用[原版 OCRBench](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench)，保留五类全部题目，另报类别分数。论文的 838 不能作 ScienceQA 的比较分母。

核对作者提交 `d2109f573da841151355976b66b06dade991388b`。公开仓库含[量化算子](https://github.com/ZunhaiSu/OScaR-KV-Quant/blob/d2109f573da841151355976b66b06dade991388b/kv_cache_compression/quarot_utils.py#L607-L656)和[文本 Qwen3 评测入口](https://github.com/ZunhaiSu/OScaR-KV-Quant/blob/d2109f573da841151355976b66b06dade991388b/evaluation/scripts/run_qwen3_suite.py#L14-L40)。所查提交没有可直接复跑 Qwen3-VL 的 OCRBench 入口。OS64 是作者算子在本地模型上的 64 分组适配。即使改为 128 分组，仍要核对残留段、旋转路径、提示与评分。作者的 [quantize_prefill](https://github.com/ZunhaiSu/OScaR-KV-Quant/blob/d2109f573da841151355976b66b06dade991388b/kv_cache_compression/quarot_utils.py#L865-L889) 在序列长度小于或等于缓冲长度时保留整段，不应把这些题删掉。

## CATR 的两种配置

以下均为 Qwen3-VL-4B-Instruct 的论文报告值。[表 1 和 2](https://arxiv.org/pdf/2612.04275#page=6)区分各自配置与名义 INT2。两表的 BF16 结果都是 ScienceQA 93.26%，五项均值 84.04%。

|设置|方法|ScienceQA-IMG|OCRBench|五项均值|有效位宽|
|---|---|---:|---:|---:|---:|
|各自配置|OScaR|92.96%|87.00%|83.70%|4.41|
|各自配置|CATR|93.01%|86.10%|83.68%|3.31|
|名义 INT2|OScaR|93.01%|84.90%|83.04%|未列|
|名义 INT2|CATR|93.26%|85.00%|83.53%|未列|

[附录 A](https://arxiv.org/pdf/2612.04275#page=11)的有效位宽为首答案前持久缓存总字节乘 8，再除以原始 K 与 V 标量总数。计入码字、BF16 残留、量化参数和持续保存的元数据。3.31 是该文各自配置下汇总的有效位宽，不能当作每张图或单独 ScienceQA 的硬上限。名义 INT2 只在支持时对齐 BF16 保留策略，无法推出逐题同字节。两个论文报告的 OScaR OCRBench 分数本身已有差异，只用本地成对实测判断改造收益。

[算法与推理](https://arxiv.org/pdf/2612.04275#page=4)先在最后一个提示 token 之前截断 BF16 预填充，通常用最后 16 个查询中前 8 个拟合，其余用于诊断。按模态分池，每块 64 个位置，每窗 4 块，每块可移动 4 个 K。V 逐 token 量化，未满块保留 BF16。生成期间新满块依到达次序量化。CATR 的[吞吐测试](https://arxiv.org/pdf/2612.04275#page=8)排除了预填充、初始重组及首 token 区间，不能替代端到端测量。

## ScienceQA 与计分

[ScienceQA 作者仓库](https://github.com/lupantech/ScienceQA)的完整 test 有 4,241 题。[CATR 附录 A.4](https://arxiv.org/pdf/2612.04275#page=11)采用其中含图的全部 2,017 题，贪心生成上限 16 个新 token，提取选项后精确匹配。另四项为 AI2D test 3,088 题、DocVQA validation 5,349 题、MMStar 1,500 题、OCRBench 1,000 题。

- 保留全部题 ID。同图异题分别计分，区间可按相同 RGB 摘要成组重抽。另报与开发集同图的数量及排除后敏感性。
- [lmms-eval 的任务定义](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/scienceqa/scienceqa_img.yaml)采用 ScienceQA-IMG test、最多 16 个新 token。[评分函数](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/scienceqa/utils.py)含选项抽取和回退规则。仅取开头字母与此实现可能不同。CATR 未在上述协议中给出可逐行核验的具体解析器。冻结提示、解析器版本和主评分，保留原文，另报格式敏感性。
- 对每题分别核对持久字节，辅助表和预先保存的路由参数单列。计量相同的一步解码、完整答案、编码和临时峰值。单次编码可减少重复运算，无法单独证明浮点运算量相等。若只匹配延迟或通过统计非劣界，按相应限定表述。
- 训练或验证集上的门控搜索不读取测试反馈。预先确定候选、比较方向及多重性处理。若仅 KL 通过而金标准正确率没有改善，结论限定在该适配下的分布保真度。

## 离线评分器

[extra_score19.py](../../../../work/acl_kv_20261215/formal/extra_score19.py) 只用 Python 3.9 以上标准库。脚本 SHA-256 为 `2b4f676f8d12fe817db5cfd68f184e7f96782b31a512fed3b92fffd483582e5e`。直接执行脚本可运行合成样例自检。

- `sqa(text, choices)` 接受选项列表或数量，返回大写字母或空值。脚本内保留 [lmms-eval b328f2b2 的通用选项解析器](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/_task_utils/mcq_extract.py) 和许可证。按[任务评分函数](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/scienceqa/utils.py)先识别字母，再尝试解析完整回答，最后保留开头大写选项紧接英文句点的回退规则。调用方自行比对金标。更换解析器只复核已有回答，不能修正与[默认提示](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/scienceqa/scienceqa_img.yaml)不同引起的生成差异。
- `ocr(text, answers, dataset, question_type)` 用 [OCRBench 作者示例 c8430324](https://github.com/Yuliang-Liu/MultimodalOCR/blob/c84303246e6a1a467ade2983f61349b8e2a8851d/OCRBench/example.py#L120-L151)的判分规则。答案可以是单个字符串或列表，任意规范化答案为输出子串即记 1。若数据来源字段为 HME100k，删除首尾空白、内部换行与 ASCII 空格，保留字母大小写。其他来源转小写，删首尾空白，换行转空格，保留标点和连续空格。题型只用于汇总。子串命中允许含解释的长回答得分。
- `ocr_lmms` 按[新版 lmms-eval 实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/ocrbench/utils.py)，对非 HME100k 另将全角 ASCII 和全角空格折叠，两侧同时处理。[echo840/OCRBench 任务配置](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/ocrbench/ocrbench.yaml)默认用去首尾空白的问题，不加前后缀，贪心、单束，最多 128 个新 token。
- `ocr_summary(rows, require_full=True)` 接收逐题的题型与 0/1 分数，核对识别、场景问答、文档问答、信息抽取、手写数学五类题数依次为 300、200、200、200、100，输出各类与总体题数、答对数和准确率。总体计分按题数汇总。唯一 ID 由上层核验，缺失题不能静默跳过。

额外用合成文本与固定上游实现独立交叉核对。ScienceQA 3,864 次选项判定、原 OCRBench 与 lmms-eval 各 4,800 次判定均一致。检查包含大小写、全角、混合空白、多答案、冲突标签、括号和空输出。验证未读取正式测试的任何模型回答。
