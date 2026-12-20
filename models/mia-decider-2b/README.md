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

# Mia Decider 2B｜5,372 条中文短文本，14.31 秒判完

在同一张 RTX 4090 上，模型权重没动，5,372 条中文短文本的分类时间从 **41.76 秒缩短到 14.31 秒**。诀窍在题目上。

「判断文本作者表达的整体情感倾向。」这道题，连同正面、中性和负面三个选项的定义，从第一条到第五千多条，一个字也没变。我们把题面缓存起来，后面每批只处理新文本。

每秒 **375 条**。5,372 条测试文本里，判对了 **4,734 条，准确率 88.12%**。

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-decider-2b) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b) · Apache-2.0

## 600 条真实中文短文本，Mia Decider 准确率 90.5%

我们从留出集抽了 600 条电商评论、社交帖子和文章片段，按同一套情感定义给三个模型计分。这一次，**Mia Decider 比 Claude Sonnet 多答对 10 条，比 Luna 多答对 11 条**。

| 模型 | 答对条数 | 三分类准确率 |
| --- | ---: | ---: |
| **Mia Decider 2B** | **543** | **90.5%** |
| Claude Sonnet | 533 | 88.8% |
| Luna | 532 | 88.7% |

这批题来自项目内部的 600 条抽样对照，参考标签经过大模型重标。褒贬并存、无法归为一方的文本按中性计。

## 「没话说」和「没表态」

| 原文 | 负面 | 中性 | 正面 |
| --- | ---: | ---: | ---: |
| 这家店的服务真的没话说 | 0.17% | 0.40% | **99.43%** |
| 本次记录涉及这家快递网点，相关信息来自页面与服务记录 | 0.01% | **99.98%** | 0.01% |

同样出现「服务」，一句在夸，一句只记录信息。每条文本直接返回三个概率，批量统计时不用再解析生成的回答。

## 快速开始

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

texts = ["房间很干净，就是隔音太差，一晚上没睡好", "这家店的服务真的没话说"]
for text, result in zip(texts, schema.batch(texts)):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])
```

第一条评论同时夸了卫生、批评了隔音，整句判为中性。想把两部分拆开统计，可以[继续提取好评和投诉的原话](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)。

## 同一份权重，怎样从每秒 129 条提到 375 条

训练时，我们让一半样本把题面放在原文之前。推理时用 `model.schema(questions)` 缓存题面计算结果，再用 `schema.batch(texts)` 逐批分类。

| RTX 4090，每批 64 条 | 5,372 条用时 | 每秒条数 |
| --- | ---: | ---: |
| [原文在前，逐批计算](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/state-first-throughput.json) | 41.76 秒 | 129 |
| [题目在前，缓存题面并使用 CUDA Graphs](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/throughput.json) | **14.31 秒** | **375** |

如果只有时间复核 100 条，可以按每条文本的最高概率从低到高排序，先读最靠前的 100 条。我们用另外 4,926 条中文短文本校准概率，留出集上的预期校准误差（ECE）为 0.0102。

需要正负二选一时，比较正面和负面的概率即可。用这个方法，在留出集有明确正负标签的文本上，准确率为 **97.8%**。

批量处理前，按训练时的方式[归一化文本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)。

[下载留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl) · [查看十款模型的完整评测](https://github.com/leafiy/mia/blob/main/docs/report.md)

### 再给客服工单加两道题

同一份 Decider 权重也接受自定义问题。比如一条快递投诉，同时判断是否紧急、应该分给谁处理。

```python
result = model.system_one('快递三天没到，客服也不回', {
    'urgent': {'type': 'noul', 'instructions': '这条需要当天处理吗？'},
    'topic': {'type': 'choice', 'instructions': '主要在说什么？', 'criteria': {'物流': None, '质量': None, '服务': None}}})
print(result)
```

要提供 HTTP 接口，可以用 [Decider](https://github.com/Mapika/decider) 的 `scripts/serve.sh mia-decider-2b/final 8000` 启动服务，请求路径是 `POST /v1/systemone`。

## 开源预告 · Mia Pro 和 Mia J28H

「这家民宿差评，住了三天完全不想退房。」Mia J28H 判正面。「这隔音效果绝了，楼上小孩背的课文我都会了。」它判负面。

**150 道「阴阳怪气」的题，J28H 答对 141 道。** 专挑这种中文反话试下来，J28H 跟 Opus、Astra 两位老师也能打得有来有回。

Mia Pro 和现版 Decider 同为 2B。149 条日常难句，Decider 答对 26 条，**Pro 答对 97 条**，多了 71 条。

[两款候选版的训练故事和盲评成绩](https://github.com/leafiy/mia#即将开源的-mia-j28h-和-mia-pro) · 正式版即将开源

## 模型和训练数据

| 项目 | 说明 |
| --- | --- |
| 底座 | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（Hub revision `533964da`），Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段 |
| 参数量 | 1,882M |
| 输出 | `负面 / 中性 / 正面` 三类概率（按 `questions.json` 的 `criteria` 顺序）。温度 0.9989 已写进 `final/decider_config.json` |
| 权重 | `final/model.safetensors`，bf16，约 3.8G |
| 训练数据 | 76,112 条中文短文本，褒贬并存的归为中性。另混 15% decider 自带的通用决策题（13,432 条）防止遗忘 |
| 训练 | decider 的 `python -m decider.train`，1 轮 466 步，每步 32,768 token，lr 8e-6，RTX 4090 约 50 分钟 |
| 留出测试 5,372 条 | 准确率 0.8812 · Macro-F1 0.8705 · 召回 负 0.851 / 中 0.876 / 正 0.903 · ECE 0.0102 |
| 30 行业 900 条 | 准确率 0.9400 · Macro-F1 0.9397 |
| 速度 | RTX 4090，bf16，batch 64，每秒 375 条 |
| 显存 | batch 16 约 6.6G，batch 64 约 19G |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4` 或 [decider](https://github.com/Mapika/decider) commit `a5120cc` |
| 许可 | Apache-2.0 |

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

Chinese sentiment classification with calibrated probabilities for three labels.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
