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

# Mia Qwen3.5 2B｜中文情感三分类，中性召回率 89.2%

> 今天去了趟银行，排了二十分钟

读到「排了二十分钟」，我很容易替发帖人补一句「太慢了」。他自己没这么说。

再看「菜不错就是贵」。这一句态度很明确，菜好，价钱不讨喜。

Mia Qwen3.5 把两句都判为**中性**。第一句是客观记录，第二句有褒有贬。做舆情统计时，可以把这批中性文字留出来细读。

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-qwen3.5-2b) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-qwen3.5-2b) · Apache-2.0

## 2,612 条中性文本，认出 2,329 条

5,372 条测试文本中，将近一半的参考标签是中性。三款 Mia 分类模型里，Qwen3.5 版认出的中性文本最多，比 Decider 多 40 条，比 Laya 多 317 条。

| 模型 | 认出的中性文本 | 中性召回率 |
| --- | ---: | ---: |
| **Mia Qwen3.5 2B** | **2,329** | **89.2%** |
| [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 2,289 | 87.6% |
| [Mia Laya](https://github.com/leafiy/mia/tree/main/models/mia-laya) | 2,012 | 77.0% |

## 给 Qwen3.5 换一个输出层

用原版 Qwen3.5-2B 按三类定义直接作答，准确率是 63.72%。我们保留文本主干，接上线性分类头，再用 76,112 条中文短文本全量微调。同一批题，准确率提高到 **87.10%**。

只需 PyTorch 和 Transformers。最后一个有效位置的隐状态经过分类头，直接得到三类分数。单张 RTX 4090 每批 64 条，**每秒处理 626 条**。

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

texts = ['今天去了趟银行，排了二十分钟', '菜不错就是贵']
enc = tok([cfg['template'].format(text=t) for t in texts], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
with torch.inference_mode():
    probs = (model(**enc).logits.float() / cfg['temperature']).softmax(-1)
for t, p in zip(texts, probs):
    print(t, cfg['labels'][p.argmax().item()], dict(zip(cfg['labels'], [round(x, 3) for x in p.tolist()])))
```

模型按 `sentiment-config.json` 中的标签顺序输出概率。推理时保留右侧填充，使用配置中保存的温度 1.7063。

## 「还没用过」和「菜不错就是贵」怎么分开

做满意度统计时，先保留中性这一列。要进一步区分「还没用过」和「菜不错就是贵」，可以用 [Mia Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) 提取原话，同时出现积极、消极片段的那一批就是重点。

训练时我们把 3,502 条褒贬混合的样本归入了中性。训练文本长 5 到 100 字。批量处理前，按训练时的方式[归一化文本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)。

[查看完整评测](https://github.com/leafiy/mia/blob/main/docs/report.md) · [下载评测集](https://github.com/leafiy/mia/tree/main/data/eval)

## 开源预告 · Mia Pro 和 Mia J28H

「这家民宿差评，住了三天完全不想退房。」Mia J28H 判正面。「这隔音效果绝了，楼上小孩背的课文我都会了。」它判负面。

**150 道「阴阳怪气」的题，J28H 答对 141 道。** 专挑这种中文反话试下来，J28H 跟 Opus、Astra 两位老师也能打得有来有回。

Mia Pro 和现版 Decider 同为 2B。149 条日常难句，Decider 答对 26 条，**Pro 答对 97 条**，多了 71 条。

[两款候选版的训练故事和盲评成绩](https://github.com/leafiy/mia#即将开源的-mia-j28h-和-mia-pro) · 正式版即将开源

## 模型和训练数据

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
| 对照 | 未微调的原版 Qwen3.5-2B 用同样的三类定义零样本作答，留出测试 0.6372，900 条 0.7944 |
| 速度 | RTX 4090，bf16，batch 64，每秒 626 条 |
| 依赖 | `torch>=2.14`，`transformers>=5.17`（含 `qwen3_5`） |
| 许可 | Apache-2.0 |

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-qwen3.5-2b) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

Three-way Chinese sentiment classification with a Qwen3.5 text backbone and a linear head.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
