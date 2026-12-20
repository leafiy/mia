---
license: apache-2.0
language:
- zh
pipeline_tag: text-generation
library_name: transformers
base_model: Qwen/Qwen3.5-2B
tags:
- keyphrase-extraction
- keyword-extraction
- chinese-keyword-extraction
- chinese
- 关键词提取
- 关键词抽取
- 关键短语抽取
- 中文关键词提取
- mia
tasks:
- text-generation
domain:
- nlp
frameworks:
- pytorch
---

# Mia Keyphrase 2B · 从一段中文里摘出完整的关键短语

> 老旧小区改造中加装电梯的资金分摊一直是难点

Mia Keyphrase 提取出三个短语。

```json
{"keyphrases":["老旧小区改造","加装电梯","资金分摊"]}
```

只摘「资金」，会漏掉最关键的两个字「分摊」。输入政策文件、论文摘要或同一话题下的几条评论，**每段最多 500 字，返回至多 10 个短语**，按重要性排列。无需预设词表。

在 298 段有参考答案的材料上，**Mia Keyphrase 2B 逐字 F1 为 52.46%，Chinese Decision Unified 0.8B 为 23.05%**。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) · [Hugging Face 介绍](https://huggingface.co/leafiy/mia-keyphrase-2b) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-keyphrase-2b)

Chinese keyphrase extraction with up to ten phrases ranked by importance.

## 参考答案里排在前三的短语，Mia 找到 562 个，0.8B 找到 278 个

Mia Keyphrase 2B 和 Chinese Decision Unified 0.8B 读了同样的 300 段中文材料。去掉参考答案为空的两段，余下 298 段有 2,453 个参考短语。

每段参考答案的前三个短语合计 894 个。它们只要出现在模型返回的最多 10 个短语中，就计入「前三覆盖率」。**逐字 F1 看全部 2,453 个参考短语**，每段去重后逐字匹配。

| 模型与设置 | 查准率 | 召回率 | 逐字 F1 | 前三覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Keyphrase 2B** | **53.16%** | **51.77%** | **52.46%** | **62.86%** |
| 0.8B 单类，默认 | 32.00% | 0.33% | 0.65% | 0.45% |
| 0.8B 七类，默认 | 23.96% | 10.07% | 14.18% | 13.76% |
| 0.8B 七类，开发集设置 | 21.07% | 25.44% | 23.05% | 31.10% |
| 0.8B 七类，开发集设置，分窗 | 20.42% | 24.70% | 22.36% | 29.08% |

## 快速开始

```bash
pip install "torch>=2.14" "transformers>=5.17" modelscope
modelscope download --model leafiy2/mia-keyphrase-2b --local_dir mia-keyphrase-2b
(cd mia-keyphrase-2b && sha256sum -c final.sha256)
```

```python
import json, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

final = 'mia-keyphrase-2b/final'
tok = AutoTokenizer.from_pretrained(final); tok.padding_side = 'left'
model = Qwen3_5ForConditionalGeneration.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(final + '/keyphrase-config.json', encoding='utf-8'))

text = '老旧小区改造中加装电梯的资金分摊一直是难点'   # 不超过 500 字，长材料先切段
msg = [{'role': 'user', 'content': cfg['user_template'].format(text=text)}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors='pt', add_special_tokens=False).to('cuda')
out = model.generate(**enc, max_new_tokens=cfg['max_new_tokens'], do_sample=False, eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'))
raw = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
print(raw[len('{"keyphrases":["'):-len('"]}')].split('","'))   # 短语里偶尔带没转义的引号，这样切比 json.loads 稳
```

## 从一个类型改成七个，0.8B 多找到了 239 个短语

在全部 2,453 个参考短语里，只给「关键短语」一种定义，0.8B 在默认设置下命中 8 个。改成人名、地点、组织机构、产品或作品、专业术语、主题词、事件或措施七类，各写一句中文定义，命中数升到 247 个。再用开发集选阈值，命中 **624 个**。

- **长段落分开读。** 286 段超过 300 字。0.8B 每次最多读 300 字，相邻窗口重叠 30 字，合并去重后按置信度取前 10 个，逐字 F1 为 22.36%。
- **只评原文里有的词。** 121 个参考短语无法从原文逐字摘出。去掉它们，仍然整段输入，Mia 和 0.8B 的 F1 分别为 53.80% 和 23.57%。

单张 RTX 3080 上，七类设置的 0.8B 每秒处理 15.27 段，Mia 每秒处理 10.71 段。

### 标注、阈值和计时

Luna 提供参考答案。Mia 按同一套标注规范微调过，[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)，没有为这项任务重训。另取 200 条开发样本，按逐字 F1 从八档中选出判定偏移量 `decision_shift`，默认值为 0.75，选中值为 −3。开发集还用于在单类与七类之间选择，最终选中七类。

我们在早期选训练轮数时参考过这批材料的召回率，详见[训练记录](https://github.com/leafiy/mia/blob/main/reports/mia-keyphrase-2b/training-config.json)。逐条匹配后合计命中数、预测数与参考数，计算微平均 F1。两个模型都用 BF16，预热后各计时一遍，包含分词、推理和结果解析。

## 逐个短语盲评，平均每段 4.70 个合格短语

我们请另一个大模型先读原文写下核心短语，再给打乱顺序、隐藏来源的各组短语逐个评分。它没有参与训练数据标注。这里统计主题明确的 288 段，最后一列以这位评审写下的核心短语为准。

| 模型 | 合格 | 勉强 | 不合格 | 核心短语被摘到 |
| --- | ---: | ---: | ---: | ---: |
| `mia-keyphrase-2b` | 58.0% | 39.2% | 2.7% | 80.0% |
| 标注用的大模型 | 57.2% | 38.1% | 4.7% | 80.5% |
| StructBERT 关键短语模型（会议转写数据训练） | 17.3% | 32.1% | 50.6% | 47.5% |

Mia 和标注模型平均每段都摘出 **4.70 个合格短语**。Mia 提取的短语中，98% 的起点和终点都落在分词边界上。

## 使用建议

- 一次只看 500 字，判断不了一个短语在整篇里重不重要，长文章要先切段。
- 近四成短语被判为勉强，多是偏泛或属于次要细节。

## 底座和训练配方

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，生成模型 |
| 输入 | 一段不超过 500 字的材料，模板在 `final/keyphrase-config.json` |
| 训练数据 | 3,796 段训练，200 段开发，每个文件最多取 3 段。训练与测试来自不同文件，Luna 负责提取并排序 |
| 训练 | 低秩适配（r=32），lr 1e-4，batch 8，3 轮，RTX 4090 上 439 秒，适配已并回权重 |
| 权重 | bf16，约 4.4G |
| 速度 | RTX 4090 约 17 段/秒 |
| 依赖 | `torch>=2.14`，`transformers>=5.17` |
| 许可 | Apache-2.0 |

完整报告和训练脚本在 [GitHub](https://github.com/leafiy/mia) 的 `reports/mia-keyphrase-2b/` 和 `scripts/train-mia-keyphrase.py`。评测为什么改成逐个盲评、为什么换 4B 底座没用，见 [docs/mia-series.md](https://github.com/leafiy/mia/blob/main/docs/mia-series.md)。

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
