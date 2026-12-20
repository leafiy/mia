---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
base_model: convaiinnovations/laya-multilingual
tags:
- sentiment-analysis
- sentiment-classification
- chinese-sentiment-analysis
- text-classification
- chinese
- lightweight
- 情感分析
- 中文情感分析
- 情感分类
- 文本分类
- 舆情分析
- mia
- laya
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

# Mia Laya｜3.22 亿参数，2.72 秒分完 5,372 条中文短文本

要给一万条外卖评价分好评、差评和中性，按 Mia Laya 这次的批处理速度，**大约需要 5 秒**。

我们用一张 RTX 4090 测了 5,372 条中文短文本。Decider 2B 用时 14.31 秒，换成 Laya，只用 2.72 秒，平均每秒 **1,977 条**。

权重约 **1.3 GB**，一张 8 GB 显卡就能运行。

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-laya) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-laya) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-laya) · Apache-2.0

## 900 条行业模板句，和 Decider 2B 只差三条

我们按 30 个行业、5 种文体准备了 900 条模板句。三种情感各 300 条。Mia Laya 答对 **843 条**，Decider 2B 答对 846 条。

再看真实短文本。三款模型读的是同一批原文，Laya 的处理速度约为 Decider 的 **5.3 倍**。

| 三分类模型 | 5,372 条用时 | 每秒条数 | 三分类准确率 | 中性召回率 |
| --- | ---: | ---: | ---: | ---: |
| [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 14.31 秒 | 375 | **88.12%** | 87.6% |
| [Mia Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 8.59 秒 | 626 | 87.10% | **89.2%** |
| [Mia Laya 322M](https://github.com/leafiy/mia/tree/main/models/mia-laya) | **2.72 秒** | **1,977** | 81.72% | 77.0% |

单张 RTX 4090，每批 64 条。[5,372 条留出文本](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)来自与训练集不同的来源批次，标签经过大模型重标。[完整评测和其他开源模型对照](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 快速开始

```bash
pip install laya==0.3.20 huggingface_hub
hf download leafiy/mia-laya --local-dir mia-laya
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-laya --local_dir mia-laya
(cd mia-laya && sha256sum -c final.sha256)
```

```python
import json
from laya import load

agent = load("mia-laya/final", device="cuda")
with open("mia-laya/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

texts = ["这家店的服务真的没话说", "菜不错就是贵", "外卖送到时汤洒了一半"]
rows = [{"text": text} for text in texts]
for text, result in zip(texts, agent.predict_batch(rows, questions, batch_size=64, sort_by_length=True)):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])
```

把示例里的 `texts` 换成自己的评论列表即可。做三分类使用 `choice` 和 `probabilities`，训练的是 Laya 的选择题分类头。

## 大批量点评怎么处理

上面的示例只放了三条评论。测速时，我们每次送入 512 条，用 `sort_by_length=True` 让长度相近的文本排在一起，再按 64 条一批计算。

统计外卖或电商评价，可以直接取 `choice` 计数。想优先读最明确的投诉，就按 `probabilities["负面"]` 从高到低排序。

Laya 训练时使用了 72,610 条短文本，去掉了褒贬混合的样本。要分析「菜不错就是贵」这类评价，可以把 [Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) 和 [Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) 组合起来，分别保留对菜品和价格的态度。

批量处理前，按训练时的方式[归一化文本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)。

## 开源预告 · Mia Pro 和 Mia J28H

「这家民宿差评，住了三天完全不想退房。」Mia J28H 判正面。「这隔音效果绝了，楼上小孩背的课文我都会了。」它判负面。

**150 道「阴阳怪气」的题，J28H 答对 141 道。** 专挑这种中文反话试下来，J28H 跟 Opus、Astra 两位老师也能打得有来有回。

Mia Pro 和现版 Decider 同为 2B。149 条日常难句，Decider 答对 26 条，**Pro 答对 97 条**，多了 71 条。

[两款候选版的训练故事和盲评成绩](https://github.com/leafiy/mia#即将开源的-mia-j28h-和-mia-pro) · 正式版即将开源

## 模型和训练数据

| 项目 | 说明 |
| --- | --- |
| 底座 | [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)（revision `e4e9ddf2`），编码器 jhu-clsp/mmBERT-base（22 层，hidden 768，256k 词表）+ Laya 两层判别头 |
| 参数量 | 322M |
| 输入 | Laya 的 `state`（`{"text": ...}`）加 `questions.json` 里的三选一问题 |
| 输出 | `负面 / 中性 / 正面`。温度 1.9488 已写进 `rl_agent_config.json`，`laya.load` 会自动应用 |
| 权重 | `final/model.safetensors`，fp32，约 1.3G。另有 `rl_agent_config.json`、`encoder/config.json`、`tokenizer/` |
| 训练数据 | 72,610 条中文短文本，好评差评并存的剔除 |
| 训练 | 3 轮，有效 batch 256，AdamW 编码器 2e-5 / 头 1e-4，类别权重 balanced，RTX 3080 约 25 分钟 |
| 留出测试 5,372 条 | 准确率 0.8172 · Macro-F1 0.8028 · 召回 负 0.794 / 中 0.770 / 正 0.894 |
| 30 行业 900 条 | 准确率 0.9367 · Macro-F1 0.9362 · 中性召回 0.833 |
| 速度 | RTX 4090，batch 64，每秒 1,977 条 |
| 依赖 | `laya==0.3.20`（当时环境 torch 2.14.0、transformers 5.17.0） |
| 许可 | Apache-2.0 |

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-laya) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

High-throughput Chinese sentiment classification with a 322M-parameter encoder.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
