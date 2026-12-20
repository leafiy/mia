---
license: apache-2.0
language:
- zh
pipeline_tag: text-generation
library_name: transformers
base_model: Qwen/Qwen3.5-2B
tags:
- sentiment-analysis
- explainable-sentiment-analysis
- opinion-mining
- opinion-extraction
- sentiment-evidence-extraction
- chinese
- 情感分析
- 可解释情感分析
- 情感词提取
- 观点抽取
- mia
tasks:
- text-generation
domain:
- nlp
frameworks:
- pytorch
---

# Mia Evidence 2B｜把藏在「中性」里的投诉找出来

> 风景是真的好，但景区管理太差了，排队排了两个小时。

这位游客夸了风景，批评了管理。Mia Decider 给整句判了中性。要是只筛差评，就漏掉了一次长达两小时的排队。

我们专门训练了一个 2B 模型，**把好评和投诉分别从原文摘出来**。输入这条评论和「中性」，Mia Evidence 标出了三处依据。

| 游客的原话 | 态度 |
| --- | --- |
| 风景是真的好 | 积极 |
| 管理太差了 | 消极 |
| 排队排了两个小时 | 消极 |

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-evidence-2b) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-evidence-2b) · Apache-2.0

## 找出有褒有贬的评论，复核名单从 117 条缩到 21 条

一条评论只要同时有积极和消极依据，就列入复核名单。我们用同一条规则，比较 Mia Evidence 和 [Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b)。400 条短文本里，参考答案标出了 30 条褒贬并存的评论。

| 模型 | 需要复核 | 命中 | 误报 |
| --- | ---: | ---: | ---: |
| **Mia Evidence 2B** | **21 条** | 16 条 | **5 条** |
| Chinese Decision Unified 0.8B（开发集设置） | 117 条 | 17 条 | 100 条 |

**只差 1 条命中，人工少读 96 条。** Mia 列出的 21 条里，有 16 条确实褒贬并存，平均每看 4 条就能找到约 3 条。

## 逐字匹配，58.46% 对 24.35%

假设参考答案是「管理太差了」，单摘「太差」就漏了批评对象。这次要求一字不差。826 个参考片段里，Mia 命中 **477 个**，0.8B 命中 **244 个**。

| 模型 | 查准率 | 召回率 | 逐字 F1 | 逐字且方向一致 F1 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Evidence 2B** | **59.18%** | **57.75%** | **58.46%** | **51.96%** |
| Chinese Decision Unified 0.8B | 20.71% | 29.54% | 24.35% | 14.17% |

两个模型在同一张 RTX 3080 上处理这 400 条文本。Mia 做过情感证据微调，输入含 Decider 的整体态度。0.8B 使用发布权重、三类中文定义和开发集选出的阈值。

## 快速开始

```bash
pip install "torch>=2.14" "transformers>=5.17" huggingface_hub
hf download leafiy/mia-evidence-2b --local-dir mia-evidence-2b
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-evidence-2b --local_dir mia-evidence-2b
(cd mia-evidence-2b && sha256sum -c final.sha256)
```

```python
import json, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

final = 'mia-evidence-2b/final'
tok = AutoTokenizer.from_pretrained(final)
tok.padding_side = 'left'
model = Qwen3_5ForConditionalGeneration.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(final + '/evidence-config.json', encoding='utf-8'))

text, sentiment = '风景是真的好，但景区管理太差了，排队排了两个小时。', '中性'
msg = [{'role': 'user', 'content': cfg['user_template'].format(text=text, sentiment=sentiment)}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors='pt', add_special_tokens=False).to('cuda')
out = model.generate(**enc, max_new_tokens=cfg['max_new_tokens'], do_sample=False, eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'))
print(tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True))
```

整体态度来自 [Mia Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b)，传入时把正面写作「积极」，负面写作「消极」，中性保持不变。[两个模型连用的完整代码](https://github.com/leafiy/mia#跑一遍开头的酒店评论)

## 一条评论，原来要问 52 遍

一开始，我们把候选短语列出来，逐个判断它是不是情感依据。每条评论平均有 51.9 个候选，连题目一起算，输入约 12,500 个 token。那一版每秒处理 0.9 条。

后来直接训练模型从原文提取片段。一次生成一份 JSON，最多 5 个片段，单张 RTX 4090 每秒约 **15 条**。

输出里的 `word` 保留原文，`contribution` 表示片段在句中起的作用。要单独找反话、转折和否定，还可以读 `logic` 里的表达模式、否定标记和触发短语。

## RTX 3080 上的补充对照

给 0.8B 也提供 Decider 的整句态度，含方向 F1 从 14.17% 升到 16.66%。

| 0.8B 的输入与设置 | 逐字 F1 | 逐字且方向一致 F1 |
| --- | ---: | ---: |
| 三种贡献定义，默认设置 | 8.68% | 6.07% |
| 三种贡献定义，开发集设置 | 24.35% | 14.17% |
| 同一设置，另给整体态度 | 22.13% | 16.66% |

0.8B 每秒处理 62.33 条，Mia 每秒处理 7.54 条。Mia 同时输出词类和表达方式，计时从已有整句态度开始。

### 计分方式

Luna 提供参考答案。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)。我们另取 200 条开发样本，按逐字 F1 从八档中选出判定偏移量 `decision_shift`，默认值为 0.75，选中值为 −3。

逐条匹配后合计命中数、预测数与参考数，计算微平均 F1。两个模型都用 BF16，预热后各计时一遍，包含分词、推理和结果解析。

[查看表达模式、词语标签和部分重叠评测](https://github.com/leafiy/mia/blob/main/reports/mia-evidence-2b/eval.json)

[开源预告 · Mia Pro 和 Mia J28H](https://github.com/leafiy/mia#即将开源的-mia-j28h-和-mia-pro)　J28H 在 150 道「阴阳怪气」题里判对了 **141 道**。

## 模型和训练数据

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，生成模型 |
| 输入 | 文本 + 整体态度（积极 / 消极 / 中性），模板和标签表在 `final/evidence-config.json` |
| 训练数据 | 从 Mia 训练集里抽取 4,000 条，由 Luna 按统一规则标注，其中 3,800 条训练、200 条开发 |
| 训练 | 低秩适配（r=32，文本主干的 186 个线性层），lr 1e-4，3 轮，RTX 4090 上 219 秒，适配已并回权重。全量微调成绩与它打平 |
| 权重 | bf16，约 4.4G |
| 速度 | RTX 4090 约 15 条/秒 |
| 依赖 | `torch>=2.14`，`transformers>=5.17` |
| 许可 | Apache-2.0 |

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-evidence-2b) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

Extract positive and negative evidence from the same Chinese review.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
