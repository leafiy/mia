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

# Mia Evidence 2B · 从「中性」评论里找出批评的原话

> 风景是真的好，但景区管理太差了，排队排了两个小时。

Mia Decider 判了中性。只筛差评，这条排队投诉就漏了。

Mia Evidence 接收原文和整句态度，最多摘出 5 个片段，分别标明每个片段对整句态度的影响。

| 原文片段 | 对整句的贡献 |
| --- | --- |
| 风景是真的好 | 积极 |
| 管理太差了 | 消极 |
| 排队排了两个小时 | 消极 |

## 复核 21 条，找出 16 条有褒有贬的评论

同一条评论里只要同时出现积极和消极的依据，就把它列入复核名单。400 条短文本里，Luna 标出了 30 条褒贬并存的评论。

| 模型 | 需要复核 | 命中 | 误报 |
| --- | ---: | ---: | ---: |
| **Mia Evidence 2B** | **21 条** | 16 条 | **5 条** |
| Chinese Decision Unified 0.8B（开发集设置） | 117 条 | 17 条 | 100 条 |

**两份名单的命中数只差 1 条，复核量却差了 96 条。** 如果要求摘出的片段和参考答案逐字相同，Mia 的 F1 为 **58.46%**，Chinese Decision Unified 0.8B 为 **24.35%**。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [Hugging Face 下载](https://huggingface.co/leafiy/mia-evidence-2b) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-evidence-2b)

Chinese sentiment evidence extraction with phrase-level polarity, contribution and expression patterns.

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
tok = AutoTokenizer.from_pretrained(final); tok.padding_side = 'left'
model = Qwen3_5ForConditionalGeneration.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(final + '/evidence-config.json', encoding='utf-8'))

text, sentiment = '风景是真的好，但景区管理太差了，排队排了两个小时。', '中性'   # sentiment 用 mia-decider-2b 判出的结果：正面→积极，负面→消极，中性→中性
msg = [{'role': 'user', 'content': cfg['user_template'].format(text=text, sentiment=sentiment)}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors='pt', add_special_tokens=False).to('cuda')
out = model.generate(**enc, max_new_tokens=cfg['max_new_tokens'], do_sample=False, eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'))
print(tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True))
```

- 整体态度要先由 [mia-decider-2b](https://modelscope.cn/models/leafiy2/mia-decider-2b) 判出来再传进来。
- 输出是紧凑写法的 JSON。依据词里偶尔带没转义的引号，按固定的键顺序逐段读比 `json.loads` 稳。

## 逐字匹配，F1 为 58.46% 对 24.35%

我们在同一张 RTX 3080 上给 Mia Evidence 2B 和 Chinese Decision Unified 0.8B 输入相同的 400 条原文。826 个参考片段都能在原文中找到。每条最多摘 5 个，逐条去重后计分。比如参考答案是「管理太差了」，只摘「太差」就不算命中。

| 模型与设置 | 查准率 | 召回率 | 逐字 F1 | 逐字且方向一致 F1 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Evidence 2B** | **59.18%** | **57.75%** | **58.46%** | **51.96%** |
| 0.8B 默认 | 41.67% | 4.84% | 8.68% | 6.07% |
| 0.8B 开发集设置 | 20.71% | 29.54% | 24.35% | 14.17% |
| 0.8B 开发集设置，另给整体态度 | 22.22% | 22.03% | 22.13% | 16.66% |

最后一列还要求积极、消极或中性的贡献方向一致。Mia 的输入包含 Decider 预先算好的整体态度。0.8B 原本只读原文和三种贡献方向的定义。把相同的整体态度也写进它的类型说明，含方向 F1 从 14.17% 升到 16.66%。

0.8B 每秒处理 62.33 条，Mia 每秒 7.54 条。Mia 还会生成词类和表达方式。计时不含上游 Decider。

### 标注、阈值和计时

Luna 提供参考答案。Mia 按同一套标注规范微调过，[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)，没有为这项任务重训。另取 200 条开发样本，按逐字 F1 从八档中选出判定偏移量 `decision_shift`，默认值为 0.75，选中值为 −3。

逐条匹配后合计命中数、预测数与参考数，计算微平均 F1。两个模型都用 BF16，预热后各计时一遍，包含分词、推理和结果解析。

## 还能读出哪些信息

- **原词和语境。** 每个片段都有固有极性、对整句的贡献方向和 28 种词语标签中的一种，例如否定副词、程度副词或反讽标记词。
- **整句怎么表达。** 模型从 12 种表达模式中选一种，包括否定翻转、反讽反转、让步转折和客观状态陈述。它还会标出触发短语，判断是否有改变评价方向的否定。

## 允许部分重叠时，查准率为 80.6%

早期评测只要两个片段在原文里的位置有重叠就算命中。标注模型还把前 200 条又标了一遍，两次对整句表达模式的判断有 79.0% 一致。

| 指标 | 通用 9B 模型 | `mia-evidence-2b` | 标注模型标第二遍 |
| --- | ---: | ---: | ---: |
| 摘出的词逐字在原文里 | 0.960 | **0.989** | 0.987 |
| 摘词查准 | 0.638 | **0.806** | 0.889 |
| 摘词查全 | **0.828** | 0.795 | 0.815 |
| 词语标签判对 | 0.446 | **0.706** | 0.775 |
| 表达模式判对 | 0.463 | **0.677** | 0.790 |

表里的词语标签只统计逐字命中的词。把上游整体态度从 Decider 的判断换成标注模型的判断，表达模式一致率从 67.7% 升至 78.4%。

**即将开源** · 情感分类候选版 Mia Pro 在 149 条日常难句上答对 97 条。Mia J28H 在「阴阳怪气」专项里答对 141/150 条。 [看两款模型的实测例句](https://github.com/leafiy/mia)

## 使用建议

- 「菜很好吃，服务员态度一般」里，模型把「态度一般」归为中性。只筛褒贬并存，这一句会漏掉。
- 「是否有否定」这一项各家都不稳，标注模型自己标两遍的 F1 也只有 0.57。

## 底座和训练配方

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

完整报告和训练脚本在 [GitHub](https://github.com/leafiy/mia) 的 `reports/mia-evidence-2b/` 和 `scripts/train-mia-evidence.py`，训练过程见 [docs/mia-series.md](https://github.com/leafiy/mia/blob/main/docs/mia-series.md)。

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
