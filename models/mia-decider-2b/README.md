---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
base_model: Mapika/decider-2b
tags:
- sentiment-analysis
- sentiment-classification
- chinese-sentiment-analysis
- text-classification
- chinese
- 情感分析
- 中文情感分析
- 情感分类
- 文本分类
- 舆情分析
- mia
tasks:
- text-classification
- sentiment-classification
domain:
- nlp
frameworks:
- pytorch
metrics:
- accuracy
- f1
---

# Mia Decider 2B 发布｜中文情感三分类，留出集准确率 88.12%

我们基于 Mapika 的 decider-2b v11 训练了一个中文情感决策模型。输入一批中文短文本，一次前向计算直接给出负面、中性、正面三个选项的概率，不需要自回归生成。

**5,372 条留出文本上，三分类准确率 88.12%，Macro-F1 87.05%，预期校准误差 ECE 0.0102。** 采用题面前置、前缀缓存和 CUDA Graphs 后，单张 RTX 4090 上的吞吐从每秒 129 条提高到 375 条。

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [Hugging Face 权重](https://huggingface.co/leafiy/mia-decider-2b)

## 一、先说结论

- **三分类。** 30 个行业、5 种文体的 900 条模板句，准确率 94.00%。
- **二分类。** 从留出集选出有明确正负标签的文本，只比较正面和负面概率，准确率 97.8%。
- **部署。** BF16 权重约 3.8 GB，batch 16 时整卡显存读数约 6.5 GiB。温度已经写入配置，模型加载后直接返回校准过的概率。

## 二、决策模型怎样做情感分类

我们把任务写成一道选择题。问题是「判断文本作者表达的整体情感倾向。」三个候选项各带一段中文定义，反讽按实际态度判断，褒贬并存且无法归到一方的算中性。

训练时，对候选字母对应的 logits 计算交叉熵。推理时，在这三个候选上做温度缩放和 softmax。改业务标签时可以另写选择题，发布版的评测使用仓库里的固定题目。

我们在 `questions.json` 里保留了训练时的完整定义。分类结果既有模型选中的 `choice`，也有三项 `probabilities`。

## 三、怎么用

```bash
pip install torch "transformers>=5" "decider-ai>=1.4" huggingface_hub
hf download leafiy/mia-decider-2b --local-dir mia-decider-2b
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-decider-2b --local_dir mia-decider-2b
(cd mia-decider-2b && sha256sum -c final.sha256)
```

```python
import json
from decider.infer import Decider

model = Decider("mia-decider-2b/final")
with open("mia-decider-2b/questions.json", encoding="utf-8") as f:
    questions = json.load(f)
schema = model.schema(questions)

texts = ["这家店的服务真的没话说", "本次记录涉及这家快递网点，相关信息来自页面与服务记录"]
for text, result in zip(texts, schema.batch(texts)):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])
```

同样含有「服务」两个字，第一句在表达满意，第二句只记录信息。下表将返回的概率换算成百分数。

| 原文 | 负面 | 中性 | 正面 |
| --- | ---: | ---: | ---: |
| 这家店的服务真的没话说 | 0.17% | 0.40% | **99.43%** |
| 本次记录涉及这家快递网点，相关信息来自页面与服务记录 | 0.01% | **99.98%** | 0.01% |

### 自定义题目和 HTTP 服务

同一份 Decider 权重也接受自定义问题。比如一条快递投诉，同时判断是否紧急、应该分给谁处理。

```python
result = model.system_one('快递三天没到，客服也不回', {
    'urgent': {'type': 'noul', 'instructions': '这条需要当天处理吗？'},
    'topic': {'type': 'choice', 'instructions': '主要在说什么？', 'criteria': {'物流': None, '质量': None, '服务': None}}})
print(result)
```

要提供 HTTP 接口，可以用 [Decider](https://github.com/Mapika/decider) 的 `scripts/serve.sh mia-decider-2b/final 8000` 启动服务，请求路径是 `POST /v1/systemone`。

## 四、评测结果

[留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)有 5,372 条中文短文本。我们按来源批次划分训练集和留出集，用大模型重新标注。留出集中负面 893 条，中性 2,612 条，正面 1,867 条。

另有一套行业测试集，包含 30 个行业、5 种文体的 900 条模板句，三类情感各 300 条。下表最后一列来自行业测试集，其余指标来自留出集。ECE 衡量预测置信度与实际准确率的差距，越小越好。

| 三分类模型 | 准确率 | Macro-F1 | 中性召回率 | ECE | 行业模板句准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mia Decider 2B | **88.12%** | **87.05%** | 87.6% | **0.0102** | 94.00% |
| Mia Qwen3.5 2B | 87.10% | 85.64% | **89.2%** | 0.0159 | **94.11%** |
| Mia Laya 322M | 81.72% | 80.28% | 77.0% | 0.0357 | 93.67% |

### 与 Claude Sonnet、Luna 的同题对照

我们从留出集抽取 600 条中文短文本，按相同的三分类标准比较。Mia Decider 答对 **543 条**，比 Claude Sonnet 多 10 条，比 Luna 多 11 条。

| 模型 | 答对条数 | 三分类准确率 |
| --- | ---: | ---: |
| **Mia Decider 2B** | **543** | **90.5%** |
| Claude Sonnet | 533 | 88.8% |
| Luna | 532 | 88.7% |

### 同一份 Decider 权重，从每秒 129 条到 375 条

我们最初把原文放在题目前面。分类一条十几个字的短评，往往还得再算一遍比原文更长的题目和三个选项的定义。

训练时，我们在一半样本中采用了题目在前、原文在后的顺序。这样一来，推理时就能先计算一次固定题面的前缀，再让后续各批文本复用这份缓存。我们用同一张 RTX 4090、batch 64 跑完 5,372 条留出文本，记录了两种推理方式的用时。

| 输入顺序与推理设置 | 用时 | 每秒条数 | 三分类准确率 |
| --- | ---: | ---: | ---: |
| [原文在前，逐批计算](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/state-first-throughput.json) | 41.76 秒 | 129 | 87.62% |
| [题目在前，缓存题面，启用 CUDA Graphs](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/throughput.json) | **14.31 秒** | **375** | 88.12% |

批量调用时，先用 `model.schema(questions)` 创建一次题面缓存，再对后续批次调用 `schema.batch(texts)`。在 RTX 4090 上，batch 16 时整卡显存读数为 6,640 MiB，batch 64 时为 18,984 MiB。

## 五、训练时为什么加入 15% 的通用决策题

只用情感数据继续训练，模型每次看到的都是同一道题。为了保留底座按题目和候选定义做决策的能力，我们把 13,432 条通用决策样本混入 76,112 条中文情感样本，合计 89,544 条。训练后还在底座保留的两组英文题上做了回归评测，自定义题准确率 93.5%，路由题 92.7%。

我们另用 4,926 条中文短文本拟合温度，最终取值 0.9989，随模型一起保存。

[文本归一化脚本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py) · [下载评测集](https://github.com/leafiy/mia/tree/main/data/eval) · [查看完整评测](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 六、怎么选

如果业务只需要正负二分类，直接比较两个方向的概率。要求区分「客观陈述」和「褒贬并存」时，可将整体态度传给 [Mia Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)，筛选同时含有正负两种评价的文本做复核。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（Hub revision `533964da`），Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段 |
| 参数量 | 1,882M |
| 输出 | `负面 / 中性 / 正面` 三类概率（按 `questions.json` 的 `criteria` 顺序）。温度 0.9989 已写进 `final/decider_config.json` |
| 权重 | `final/model.safetensors`，BF16，约 3.8 GB |
| 训练 | decider 的 `python -m decider.train`，1 轮 466 步，每步 32,768 token，lr 8e-6，RTX 4090 约 50 分钟 |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4` 或 [decider](https://github.com/Mapika/decider) commit `a5120cc` |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

## 即将开源的情感模型

**Mia Pro** 仍然是 2B。我们用 97,887 条软标签重训，把人工复核时总结的 8 条判断规则写进题目。149 条日常难句，Pro 候选版答对 **97 条**，比现版 Decider 多答对 71 条。

**Mia J28H** 保留了 28 层全宽主干，约 119 亿参数。加入 10,893 条难句继续训练后，候选版在 150 道「阴阳怪气」专项题上答对 **141 道，准确率 94.0%**。120 条社交媒体文本的人工盲评中，它答对 95 条，58 条正面全部识别正确。

我们现在用 Opus 和 Astra 做教师模型。碰到中文里的反话，J28H 跟这两位老师也能打得有来有回。[看专项样例和两款候选版的训练成绩](https://github.com/leafiy/mia#开源预告)

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
