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

# Mia Decider 2B · 给中文评论多一个选项，允许中性

「服务真的没话说」是在夸店家。「相关信息来自页面与服务记录」也提到了服务，却没表态。两句都算进好评，好评率就高了。

**5,372 条留出短文本，三分类准确率 88.12%。** Mia Decider 直接返回负面、中性、正面三个概率，一张 RTX 4090 每秒处理 375 条。

| 原文 | 负面 | 中性 | 正面 |
| --- | ---: | ---: | ---: |
| 这家店的服务真的没话说 | 0.17% | 0.40% | **99.43%** |
| 本次记录涉及这家快递网点，相关信息来自页面与服务记录 | 0.01% | **99.98%** | 0.01% |

这批短文本里，**2,612 条是中性**，Mia Decider 识别出了其中的 87.6%。只看有明确褒贬的样本，按正负两类概率做二选一，准确率为 **97.8%**。

要找出最值得人工复核的评论，可以按三类中最高的概率从低到高排列。模型在留出集上的预期校准误差（ECE）为 0.0102。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-decider-2b) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b)

Chinese sentiment classification with calibrated probabilities for negative, neutral and positive comments.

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
pip install torch "transformers>=5" "decider-ai>=1.4" huggingface_hub
hf download leafiy/mia-decider-2b --local-dir mia-decider-2b
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-decider-2b --local_dir mia-decider-2b
(cd mia-decider-2b && sha256sum -c final.sha256)
```

```python
import json
from decider.infer import Decider

d = Decider('mia-decider-2b/final')           # CUDA 上默认 bf16 + CUDA graphs
questions = json.load(open('mia-decider-2b/questions.json', encoding='utf-8'))
schema = d.schema(questions)                  # 题目只算一次，之后每条只算文本本身

texts = ['这家店的服务真的没话说', '本次记录涉及这家快递网点，相关信息来自页面与服务记录']
for t, r in zip(texts, schema.batch(texts)):
    print(t, r['answers']['sentiment']['choice'], r['answers']['sentiment']['probabilities'])
# 这家店的服务真的没话说 正面 {'负面': 0.0017, '中性': 0.004, '正面': 0.9943}
# 本次记录涉及这家快递网点，相关信息来自页面与服务记录 中性 {'负面': 0.0001, '中性': 0.9998, '正面': 0.0001}
```

- 输入先做和训练时一样的归一化，用 [`normalize_text`](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)。
- 要起 HTTP 服务，decider 仓库的 `scripts/serve.sh mia-decider-2b/final 8000` 会提供 `POST /v1/systemone`。
- 它的底子是决策模型，同一份权重也能回答你自己写的选择题、是非题和打分题，这部分尚未做中文评测。

```python
d.system_one('快递三天没到，客服也不回', {
    'urgent': {'type': 'noul', 'instructions': '这条需要当天处理吗？'},
    'topic': {'type': 'choice', 'instructions': '主要在说什么？', 'criteria': {'物流': None, '质量': None, '服务': None}}})
```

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

- 一条里好评差评都有时判为中性。只需要正负两类时，比较正面和负面的概率，别直接取三类里最大的那个。
- 训练文本都在 100 字以内，长评论上准确率会下降。
- 三类里负面召回最低（留出测试 0.851），漏掉的多是不带评价词的负面事实陈述。
- 只有 CUDA 上的题目缓存路径快，CPU 或 Apple 芯片上慢得多。

## 底座和训练配方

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
| 速度 | RTX 4090，bf16，batch 64：每秒 375 条 |
| 显存 | batch 16 约 6.6G，batch 64 约 19G |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4` 或 [decider](https://github.com/Mapika/decider) commit `a5120cc` |
| 许可 | Apache-2.0 |

[完整评测](https://github.com/leafiy/mia/tree/main/reports/mia-decider-2b) · [评测脚本](https://github.com/leafiy/mia/tree/main/scripts)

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
