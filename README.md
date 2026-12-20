# Mia 中文情感分析与关键词提取

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-leafiy%2Fmia--decider--2b-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/leafiy/mia-decider-2b)
[![ModelScope](https://img.shields.io/badge/ModelScope-leafiy2%2Fmia--decider--2b-624AFF)](https://modelscope.cn/models/leafiy2/mia-decider-2b)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](#许可)

[下载六个中文模型](#六个中文模型和下载地址) · [快速开始](#快速开始) · [英文模型](#英文模型) · [English](#english)

## Mia Pro 和 Mia J28H 即将开源

> 这隔音效果绝了，楼上小孩背的课文我都会了。
>
> 这家民宿差评，住了三天完全不想退房。

第一句说「绝了」，其实在抱怨。第二句写「差评」，却舍不得退房。**Mia J28H 两句都判对了。**

我们拿了 150 条「阴阳怪气」的中文考它。它答对了 **141 条，准确率 94.0%**。Opus 和 Astra 是我们现在的教师模型。专挑这种反话试下来，J28H 跟两位老师也能打得有来有回。

**Mia Pro 仍然只有 2B。** 在同一组 149 条日常难句里，现版 Mia Decider 答对 26 条，Mia Pro 答对 **97 条**。这次我们用 97,887 条软标签重新训练，再把人工复核时总结的 8 条判断规则写进题目。比如，一个人没抢到票，发帖时顺手打了个「哈哈」，也可能是在抱怨。

**Mia J28H 有 28 层，主干约 119 亿参数。** 加练 10,893 条难句后，它在另一组 99 条自编难句上答对 82 条。我们又从小红书标题、正文、评论和微博里各选了 30 条做盲评。J28H 在 120 条里**答对 95 条**，比现版 Mia Decider 多 7 条，58 条正面一条也没漏。

以上是 `mia-pro` 和 `mia-j28h` 两款候选版的实测成绩。正式版还在继续优化。

## 中文评论，先选哪个模型？

给中文评论分正面、中性和负面，**Mia Decider 2B 在 5,372 条留出短文本上准确率为 88.12%**。如果还有几十万条评论等着处理，轻量版 Mia Laya 只有 3.22 亿参数，单张 RTX 4090 每秒能处理 **1,977 条**。

想知道作者在夸什么、抱怨什么，可以在三分类之后接一个 Evidence。研究愤怒、悲伤等情绪的强弱，用 VAD。整理整段材料的关键词，用 Keyphrase。六个模型分别提供权重，按需下载。

## 六个中文模型和下载地址

| 要做什么 | 模型 | 特点 | ModelScope | Hugging Face |
| --- | --- | --- | --- | --- |
| 统计评论中的正面、中性和负面 | [`mia-decider-2b`](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 留出集准确率 88.12% | [下载](https://modelscope.cn/models/leafiy2/mia-decider-2b) | [下载](https://huggingface.co/leafiy/mia-decider-2b) |
| 用 Transformers 分类，重视中性召回 | [`mia-qwen3.5-2b`](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 中性召回率 89.2% | [下载](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) | [下载](https://huggingface.co/leafiy/mia-qwen3.5-2b) |
| 批量处理大量短评 | [`mia-laya`](https://github.com/leafiy/mia/tree/main/models/mia-laya) | RTX 4090 每秒 1,977 条 | [下载](https://modelscope.cn/models/leafiy2/mia-laya) | [下载](https://huggingface.co/leafiy/mia-laya) |
| 区分情绪种类，衡量情绪强度 | [`mia-vad-2b`](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) | 一次调用返回六组概率 | [下载](https://modelscope.cn/models/leafiy2/mia-vad-2b) | [介绍](https://huggingface.co/leafiy/mia-vad-2b) |
| 标出好评和差评的原话 | [`mia-evidence-2b`](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | 逐字 F1 58.46% | [下载](https://modelscope.cn/models/leafiy2/mia-evidence-2b) | [下载](https://huggingface.co/leafiy/mia-evidence-2b) |
| 提取完整的主题短语 | [`mia-keyphrase-2b`](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | 前三覆盖率 62.86% | [下载](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) | [介绍](https://huggingface.co/leafiy/mia-keyphrase-2b) |

六款已发布的中文模型均采用 Apache-2.0 许可。VAD 和 Keyphrase 的权重在 ModelScope，Hugging Face 提供这两款的介绍和用法。

## 中性评论里的好评和差评

> 房间很干净，就是隔音太差，一晚上没睡好

这条住客评价，Mia Decider 判为**中性**。如果只统计负面评论，就漏了一次隔音投诉。

把原句和「中性」一起输入 Mia Evidence，模型把「很干净」标为积极，把「隔音太差」和「没睡好」标为消极。卫生得了好评，隔音挨了批评。

在 400 条短文本里，参考答案标出了 30 条有褒有贬的评论。**Mia Evidence 标出 21 条，命中 16 条。Chinese Decision Unified 0.8B 标出 117 条，命中 17 条。** 两份名单的命中数只差 1 条，人工要看的评论却差了 96 条。

## 「资金」和「资金分摊」差在哪儿

> 老旧小区改造中加装电梯的资金分摊一直是难点

Mia Keyphrase 摘出「老旧小区改造」「加装电梯」「资金分摊」。如果只留下「电梯」和「资金」，就看不出难在钱怎么分摊。

我们取出 298 段材料里参考答案排在前三的短语，一共 894 个。在每段最多返回 10 个短语的条件下，**Mia Keyphrase 找到 562 个，Chinese Decision Unified 0.8B 找到 278 个**。

## 同一张 RTX 3080，两项抽取实测

| 任务 | Mia 2B 逐字 F1 | Chinese Decision Unified 0.8B 逐字 F1 | Mia 每秒处理量 | 0.8B 每秒处理量 |
| --- | ---: | ---: | ---: | ---: |
| [情感证据，400 条](models/mia-evidence-2b/README.md) | **58.46%** | 24.35% | 7.54 条 | 62.33 条 |
| [关键短语，300 段中 298 段计分](models/mia-keyphrase-2b/README.md) | **52.46%** | 23.05% | 10.71 段 | 15.27 段 |

只摘到「太差」，对不上「隔音太差」。逐字 F1 要求短语与参考答案完全一致，逐条去重后计算微平均。关键短语这一行统计全部 2,453 个参考短语。

Mia 按 Luna 的标注规范做过专项微调。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 直接用发布权重和中文类型说明，每项另取 200 条开发样本选择设置。两项任务上 0.8B 都更快。Evidence 使用预先算好的整体态度，计时不含 Decider。各自的模型页列出了默认设置、补充整体态度和长文本切窗的结果。

## 快速开始

从 Mia Decider 2B 开始。加载一次题目，就能给整批评论分类。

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

批量处理时先按训练时的方式[归一化文本](scripts/prepare-laya-sentiment.py)。如果只需要两个类别，比较正负两类的概率。Decider 和 Qwen3.5 版把褒贬并存归到中性，Laya 训练时去掉了这类句子。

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

## 英文模型

情感、多维情绪、依据词和关键词四个模型有了英文版，各从对应的中文模型接着训。题目和输出格式不变，选项换成英文，顺序和中文版一样。

| 模型 | 从哪个接着训 | 英文验证集上 |
| --- | --- | --- |
| [`mia-sentiment-en-2b`](models/mia-sentiment-en-2b/README.md) | `mia-decider-2b` | 三分类准确率 0.881（中文版直接读英文 0.833），ECE 0.028 |
| [`mia-vad-en-2b`](models/mia-vad-en-2b/README.md) | `mia-vad-2b` | 效价 r 0.883、唤醒度 r 0.844，整体态度 0.829（中文版 0.786） |
| [`mia-evidence-en-2b`](models/mia-evidence-en-2b/README.md) | `mia-evidence-2b` | 摘词查准 0.899、查全 0.839，表达模式 0.802（中文版 0.539） |
| [`mia-keyphrase-en-2b`](models/mia-keyphrase-en-2b/README.md) | `mia-keyphrase-2b` | 99.4% 的短语逐字在原文里，参考答案的前三个摘到 77.8%（中文版 65.1%） |

另有 [Mia Punctuation 140M](models/mia-punctuation-en-140m/README.md)，在 CPU 上用 4 个线程，每秒能给约 3,000 个英文单词纠正标点和大小写。在 BEA-2019 LOCNESS 母语作文上，71% 的改动与人工标注完全一致。

| 改之前 | 改之后 |
| --- | --- |
| However the results were clear, the new policy worked | However, the results were clear. The new policy worked. |
| The well known market closes at six , on sundays it doesnt open at all | The well-known market closes at six. On Sundays it doesn't open at all. |
| In 2019 the city opened a new riverside park which quickly became popular with families | In 2019, the city opened a new riverside park, which quickly became popular with families. |

## 训练和评测资料

[训练记录](docs/mia-series.md) · [中文情感评测报告](docs/report.md) · [评测数据](data/eval/) · [各模型的分项成绩](reports/) · [训练和评测脚本](scripts/) · [图表](docs/index.html)

## English

Mia offers six Chinese models for sentiment classification, emotion scoring, evidence extraction and keyphrase extraction. [Mia Decider 2B](models/mia-decider-2b/README.md) reaches 88.12% three-way accuracy on 5,372 held-out texts. [Mia Laya](models/mia-laya/README.md) processes 1,977 short texts per second on a single RTX 4090.

[Download the Chinese models](#六个中文模型和下载地址) · [English models](#英文模型) · [Quick start](#快速开始) · [Evaluation data](data/eval/)

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```

## 许可

- 已发布的十一个模型的权重都以 **Apache-2.0** 发布，与各自的底座一致。
- 底座：`mia-decider-2b` 和 `mia-vad-2b` 基于 [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b)（Apache-2.0，独立项目，与 TypeSafe AI 无关，底座 Qwen3.5-2B-Base），训练时混入的回放题来自 decider 仓库的 `teacher_data/`（同一许可）。`mia-qwen3.5-2b`、`mia-evidence-2b`、`mia-keyphrase-2b` 基于 Qwen3.5-2B（Apache-2.0）。`mia-laya` 基于 convaiinnovations/laya-multilingual（Apache-2.0），编码器为 jhu-clsp/mmBERT-base。Kev 与 CLM（均为 Apache-2.0）只用于对照，没有进入任何发布权重。
- `mia-punctuation-en-140m` 基于 [Horizon-Labs/punctuation-restoration-small](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)（Apache-2.0，编码器为 jhu-clsp/mmBERT-small，MIT），两者的声明见模型目录下的 `NOTICE`。训练文本来自英文维基百科（CC BY-SA 4.0）、FineWeb 与 FineWeb-Edu（ODC-By 1.0）。
- `mia-vad-2b` 评测用的 CVAT 与 SMP2020-EWECT 不在本仓库里，请按各自发布方的条款下载使用。
- `mia-punctuation-en-140m` 评测用的 BEA-2019 W&I+LOCNESS 不在本仓库里，请按发布方的条款下载使用。
- 四个英文版各从对应的中文模型接着训，底座同中文版：`mia-sentiment-en-2b`、`mia-vad-en-2b` 经 decider-2b，`mia-evidence-en-2b`、`mia-keyphrase-en-2b` 经 Qwen3.5-2B。训练和评测用到的公开语料（见各模型卡）不在本仓库里，请按各自发布方的条款下载使用。
- 本仓库的代码、报告与评测数据的许可待定。

## 致谢

Laya（convaiinnovations）、Horizon Labs、Qwen 团队、jhu-clsp 的 mmBERT、decider（Mapika）、Kev（jaredpalmer）、CLM（Contrastive-LM），以及 ChnSentiCorp、online_shopping_10_cats、eprstmt、weibo_senti_100k、DMSC、CVAT（Chinese EmoBank）、SMP2020-EWECT、BEA-2019 W&I+LOCNESS、Wikipedia、FineWeb，以及英文版用到的 DynaSent、TweetEval、Amazon Reviews 2023、GoEmotions、Tweet Sentiment Extraction、Yelp reviews、SemEval-2018 Task 1、Movie Rationales、ASTE-V2、SST-5、EmoBank、Financial PhraseBank、OpenKP、KP20k、KPTimes、Inspec、SemEval-2017 Task 10 这几个公开数据集的整理者。
