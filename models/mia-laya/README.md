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

# Mia Laya · 3.22 亿参数，每秒处理 1,977 条中文短评

同一张 RTX 4090，每批 64 条，Mia Decider 2B 每秒处理 375 条短评。换成 Mia Laya，速度提高到 **每秒 1,977 条**，约为前者的 **5.3 倍**。

权重约 1.3 GB。用一张 8 GB 显卡就能给中文短评批量标出正面、中性、负面和对应的概率。

## 900 条行业模板句，只差 3 条

Mia Laya 答对 843 条，Decider 答对 846 条。换到 5,372 条留出短文本，两者的准确率分别为 **81.72%** 和 **88.12%**。

选模型时尤其值得看中性召回率。Laya 是 77.0%，Decider 是 87.6%，Qwen3.5 版是 89.2%。训练 Laya 时去掉了褒贬并存的句子。经常遇到「房间很干净，就是隔音太差」这类评论，可以用 Decider 判整句态度，再用 Evidence 摘出两面的理由。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-laya) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-laya) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-laya)

A 322M-parameter Chinese sentiment classifier for high-throughput batches of short texts.

## Mia Pro 和 Mia J28H 即将开源

> 这隔音效果绝了，楼上小孩背的课文我都会了。
>
> 这家民宿差评，住了三天完全不想退房。

第一句说「绝了」，其实在抱怨。第二句写「差评」，却舍不得退房。**Mia J28H 两句都判对了。**

我们拿了 150 条「阴阳怪气」的中文考它。它答对了 **141 条，准确率 94.0%**。Opus 和 Astra 是我们现在的教师模型。专挑这种反话试下来，J28H 跟两位老师也能打得有来有回。

**Mia Pro 仍然只有 2B。** 在同一组 149 条日常难句里，现版 Mia Decider 答对 26 条，Mia Pro 答对 **97 条**。这次我们用 97,887 条软标签重新训练，再把人工复核时总结的 8 条判断规则写进题目。比如，一个人没抢到票，发帖时顺手打了个「哈哈」，也可能是在抱怨。

**Mia J28H 有 28 层，主干约 119 亿参数。** 加练 10,893 条难句后，它在另一组 99 条自编难句上答对 82 条。我们又从小红书标题、正文、评论和微博里各选了 30 条做盲评。J28H 在 120 条里**答对 95 条**，比现版 Mia Decider 多 7 条，58 条正面一条也没漏。

以上是 `mia-pro` 和 `mia-j28h` 两款候选版的实测成绩。正式版还在继续优化。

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

agent = load('mia-laya/final', device='cuda')
questions = json.load(open('mia-laya/questions.json', encoding='utf-8'))
result = agent.predict_batch([{'text': '这家店的服务真的没话说'}], questions, batch_size=1)[0]
print(result['answers']['sentiment'])   # choice / probabilities / confidence
```

输入先做和训练时一样的归一化，用 [`normalize_text`](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)。

## 三分类和正负二选一，分开看成绩

5,372 条留出文本中，2,612 条的参考答案是中性。只分正负的模型在这些题上没有合适的选项。

| 模型 | 留出集三分类 | 30 行业三分类 | 留出集正负二选一 | 每秒条数 |
| --- | ---: | ---: | ---: | ---: |
| [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | **88.12%** | 94.00% | **97.8%** | 375 |
| [Mia Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 87.10% | **94.11%** | 97.2% | 626 |
| [Mia Laya](https://github.com/leafiy/mia/tree/main/models/mia-laya) | 81.72% | 93.67% | 95.4% | 1,977 |
| [Cardiff NLP · XLM-R](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | 69.3% | 66.4% | 92.1% | 3,650 |
| [lxyuan · DistilBERT](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student) | 48.6% | 56.0% | 88.5% | 6,699 |
| [Tabularis · 五档合成三类](https://huggingface.co/tabularisai/multilingual-sentiment-analysis) | 62.2% | 77.7% | 83.7% | 6,556 |
| [Erlangshen 330M](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment) | 仅正负 | 仅正负 | 88.0% | 1,378 |
| [Erlangshen 110M](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment) | 仅正负 | 仅正负 | 87.1% | 3,809 |
| [UER 大众点评](https://huggingface.co/uer/roberta-base-finetuned-dianping-chinese) | 仅正负 | 仅正负 | 88.5% | 3,812 |
| [UER 京东](https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese) | 仅正负 | 仅正负 | 83.9% | 3,795 |

三分类的第二套题有 900 条模板句，覆盖 30 个行业、5 种文体。正负二选一仅统计有明确正负标签的文本，取正负概率更高的一类。速度在同一张 RTX 4090 上测得。

酒店和商品评论上，Erlangshen 330M 表现突出。它在 ChnSentiCorp、网购评论和 eprstmt 上的二分类准确率分别为 96.8%、98.9% 和 99.7%，三项都高于这三款 Mia 模型。

[下载三分类评测集](https://github.com/leafiy/mia/tree/main/data/eval) · [查看全部模型在微博、豆瓣、酒店和商品评论上的成绩](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 使用建议

- 中性召回 0.770，低于 2B 的两个版本，错法多是把中性判成正面或负面。
- 训练时去掉了好评差评并存的文本，这类文本的输出没有定义。
- 只训练了三分类的 choice 头，返回里的 `act_probability` 没有训练过，别拿它做分流。
- 训练文本都在 100 字以内，长评论上准确率会下降。

## 底座和训练配方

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
| 速度 | RTX 4090，batch 64：每秒 1,977 条 |
| 依赖 | `laya==0.3.20`（当时环境 torch 2.14.0、transformers 5.17.0） |
| 许可 | Apache-2.0 |

完整报告和训练脚本在 [GitHub](https://github.com/leafiy/mia) 的 `reports/mia-laya/` 和 `scripts/train-laya-sentiment.py`。

## 六个中文模型和下载地址

| 要做什么 | 模型 | 特点 | ModelScope | Hugging Face |
| --- | --- | --- | --- | --- |
| 统计评论中的正面、中性和负面 | [`mia-decider-2b`](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 留出集准确率 88.12% | [下载](https://modelscope.cn/models/leafiy2/mia-decider-2b) | [下载](https://huggingface.co/leafiy/mia-decider-2b) |
| 用 Transformers 分类，重视中性召回 | [`mia-qwen3.5-2b`](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 中性召回率 89.2% | [下载](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) | [下载](https://huggingface.co/leafiy/mia-qwen3.5-2b) |
| 批量处理大量短评 | [`mia-laya`](https://github.com/leafiy/mia/tree/main/models/mia-laya) | RTX 4090 每秒 1,977 条 | [下载](https://modelscope.cn/models/leafiy2/mia-laya) | [下载](https://huggingface.co/leafiy/mia-laya) |
| 区分情绪种类，衡量情绪强度 | [`mia-vad-2b`](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) | 一次调用返回六组概率 | [下载](https://modelscope.cn/models/leafiy2/mia-vad-2b) | [介绍](https://huggingface.co/leafiy/mia-vad-2b) |
| 标出好评和差评的原话 | [`mia-evidence-2b`](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | 逐字 F1 58.46% | [下载](https://modelscope.cn/models/leafiy2/mia-evidence-2b) | [下载](https://huggingface.co/leafiy/mia-evidence-2b) |
| 提取完整的主题短语 | [`mia-keyphrase-2b`](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | 前三覆盖率 62.86% | [下载](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) | [介绍](https://huggingface.co/leafiy/mia-keyphrase-2b) |

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
