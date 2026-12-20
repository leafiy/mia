---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
library_name: transformers
base_model: Qwen/Qwen3.5-2B
tags:
- sentiment-analysis
- sentiment-classification
- chinese-sentiment-analysis
- text-classification
- chinese
- qwen3.5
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

# Mia Qwen3.5 2B · 用 Transformers 做中文情感三分类

问卷里有人填「我还没用过」。把这条回答算进满意或不满意，都会影响你对满意率的估计。

我们给 Qwen3.5-2B 加了一个分类头，让它从负面、中性和正面里选。**5,372 条留出文本上，中性召回率 89.2%**，在 Mia 的三款中文三分类模型里最高。

## 同一个底座，微调前后差多少

原版 Qwen3.5-2B 按三类定义直接作答，在同一批留出文本上准确率为 63.72%。用 76,112 条中文短文本全量微调后，准确率到了 **87.10%**。

推理时，分类头只读最后一个有效位置的隐状态，一次就返回三个概率。每批 64 条，单张 RTX 4090 每秒处理 **626 条**，显存约 6.8 GB。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-qwen3.5-2b) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-qwen3.5-2b)

Chinese sentiment classification with a Qwen3.5 text backbone and a linear classification head.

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
pip install "torch>=2.14" "transformers>=5.17" huggingface_hub
hf download leafiy/mia-qwen3.5-2b --local-dir mia-qwen3.5-2b
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-qwen3.5-2b --local_dir mia-qwen3.5-2b
(cd mia-qwen3.5-2b && sha256sum -c final.sha256)
```

```python
import json, torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5TextForSequenceClassification

final = 'mia-qwen3.5-2b/final'
cfg = json.load(open(f'{final}/sentiment-config.json', encoding='utf-8'))
tok = AutoTokenizer.from_pretrained(final)          # 右侧 padding，线性注意力层要求如此
model = Qwen3_5TextForSequenceClassification.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()

texts = ['这家店的服务真的没话说', '本次记录涉及这家快递网点，相关信息来自页面与服务记录']
enc = tok([cfg['template'].format(text=t) for t in texts], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
with torch.inference_mode():
    probs = (model(**enc).logits.float() / cfg['temperature']).softmax(-1)
for t, p in zip(texts, probs):
    print(t, dict(zip(cfg['labels'], [round(x, 3) for x in p.tolist()])))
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

- 一条里好评差评都有时判为中性。只需要正负两类时，比较正面和负面的概率，别直接取三类里最大的那个。
- 训练文本都在 100 字以内，长评论上准确率会下降。
- 负面召回 0.774 是三类里最低的，漏掉的多是不带评价词的负面事实陈述。

## 底座和训练配方

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文本主干（24 层，hidden 2048，线性注意力 + 每 4 层一层全注意力），去掉视觉塔、`lm_head` 与 MTP 头，接线性分类头 |
| 参数量 | 1,882M |
| 输入模板 | `文本：{text}\n情感倾向：`，右侧 padding，不加特殊 token，取最后一个非 pad token 的隐状态 |
| 输出 | `负面 / 中性 / 正面`（`sentiment-config.json` 的 `labels`）。logits 先除以温度 1.7063 再 softmax |
| 权重 | `final/model.safetensors`，bf16，约 3.6G。`final/config.json` 是 `Qwen3_5TextConfig`，`num_labels=3` |
| 训练数据 | 76,112 条中文短文本，褒贬并存的归为中性 |
| 训练 | 全量微调 2 轮，有效 batch 256，AdamW 主干 2e-5 / 头 1e-4，6% warmup 余弦，RTX 4090 约 40 分钟 |
| 留出测试 5,372 条 | 准确率 0.8710 · Macro-F1 0.8564 · 召回 负 0.774 / 中 0.892 / 正 0.889 |
| 30 行业 900 条 | 准确率 0.9411 · Macro-F1 0.9411 · 中性召回 0.903 |
| 对照 | 未微调的原版 Qwen3.5-2B 用同样的三类定义零样本作答：留出测试 0.6372，900 条 0.7944 |
| 速度 | RTX 4090，bf16，batch 64：每秒 626 条 |
| 依赖 | `torch>=2.14`，`transformers>=5.17`（含 `qwen3_5`） |
| 许可 | Apache-2.0 |

完整报告和训练脚本在 [GitHub](https://github.com/leafiy/mia) 的 `reports/mia-qwen3.5-2b/` 和 `scripts/train-qwen-sentiment.py`。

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
