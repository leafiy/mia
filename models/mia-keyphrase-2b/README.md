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

# Mia Keyphrase 2B｜提取中文关键词，把「资金分摊」四个字留在一起

> 老旧小区改造中加装电梯的资金分摊一直是难点

只提取出「电梯」，我还得回去翻原文。看到「资金分摊」，就知道这条留言在讨论谁出钱。

Mia Keyphrase 给这句话提取了三个短语。

```json
{"keyphrases":["老旧小区改造","加装电梯","资金分摊"]}
```

每段最多 **500 字**，按重要性返回至多 **10 个原文短语**。写论文、整理政策文件或分析成批的留言，都可以直接输入原文。无需分词，也不用先建一份行业词典。

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) · [Hugging Face 模型卡](https://huggingface.co/leafiy/mia-keyphrase-2b) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-keyphrase-2b) · Apache-2.0

## 参考答案排在前三的短语，Mia 多找到了 284 个

我们选了 300 段中文材料，用 Mia Keyphrase 2B 和 [Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 各提取一次。298 段有参考答案，每段取参考答案里排在最前面的三个短语，一共 894 个。

**Mia 找到 562 个，0.8B 找到 278 个。** 每段最多输出 10 个短语，只要其中一个和参考短语逐字相同，就记一次命中。

把比较范围扩大到全部 2,453 个参考短语，Mia 逐字命中 **1,270 个**，0.8B 命中 **624 个**。

| 模型 | 查准率 | 召回率 | 逐字 F1 | 参考前三覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Keyphrase 2B** | **53.16%** | **51.77%** | **52.46%** | **62.86%** |
| Chinese Decision Unified 0.8B | 21.07% | 25.44% | 23.05% | 31.10% |

两款模型在同一张 RTX 3080 上处理相同的材料。Mia 做过关键短语微调，0.8B 使用发布权重、七类中文定义和开发集选出的阈值。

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
tok = AutoTokenizer.from_pretrained(final)
tok.padding_side = 'left'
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

长文章先分段。提取出的短语按段内的重要性排序，适合做段落索引。

## 隐去模型名字盲评，平均每段 4.70 个合格短语

同一句话，有人选「加装电梯」，有人选「资金分摊」。我想知道，两种选择在评审眼里是不是都说得通。

我们请另一个大模型先读原文，写下它认为最重要的几个短语。然后把各组输出打乱、隐去来源，请它逐个评分。

在 288 段主题明确的材料上，**Mia 平均每段选出 4.70 个合格短语，和负责训练标注的模型一样多**。此前用的 StructBERT 平均每段选出 1.03 个。

| 模型 | 每段合格短语 | 合格率 | 覆盖评审选出的核心短语 |
| --- | ---: | ---: | ---: |
| **Mia Keyphrase 2B** | **4.70** | **58.0%** | **80.0%** |
| 标注模型 Luna | 4.70 | 57.2% | 80.5% |
| StructBERT 关键短语模型 | 1.03 | 17.3% | 47.5% |

## 给 0.8B 改了两次设置

一开始只给「关键短语」一种定义，0.8B 命中了 8 个参考短语。换成人名、地点、组织机构、产品或作品、专业术语、主题词、事件或措施七类，分别写明定义，命中数就升到了 247 个。再用开发集选阈值，命中 **624 个**。

| 0.8B 的设置 | 逐字 F1 | 参考前三覆盖率 |
| --- | ---: | ---: |
| 单类，默认 | 0.65% | 0.45% |
| 七类，默认 | 14.18% | 13.76% |
| 七类，开发集设置 | 23.05% | 31.10% |
| 七类，开发集设置，按 300 字切窗 | 22.36% | 29.08% |

切窗时，相邻窗口重叠 30 字，合并去重后按置信度取前 10 个。整段输入时，七类设置的 0.8B 在 RTX 3080 上每秒处理 15.27 段，Mia 每秒处理 10.71 段。

### 计分方式

Luna 提供参考答案。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)。我们另取 200 条开发样本，按逐字 F1 从八档中选出判定偏移量 `decision_shift`，默认值为 0.75，选中值为 −3。开发集还用于在单类与七类之间选择，最终选中七类。

[训练时选用的轮数](https://github.com/leafiy/mia/blob/main/reports/mia-keyphrase-2b/training-config.json)参考了这批材料的召回率。逐条匹配后合计命中数、预测数与参考数，计算微平均 F1。两个模型都用 BF16，预热后各计时一遍，包含分词、推理和结果解析。

## 模型和训练数据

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

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-keyphrase-2b) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

Extract up to ten Chinese keyphrases per passage, ranked by importance.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
