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

# Mia Keyphrase 2B 发布｜中文关键短语抽取与重要性排序

我们基于 Qwen3.5-2B 训练了一个专门做中文关键短语抽取的模型。输入一段不超过 500 字的中文材料，模型直接返回按重要性排序的原文短语，最多 10 个。推理时无需预先分词，也无需提供类型定义或候选词表。

**在 298 段有参考答案的材料上，Mia Keyphrase 精确匹配 F1 为 52.46%，Chinese Decision Unified 0.8B 为 23.05%。** 只看参考答案中优先级最高的三个短语，Mia 的覆盖率达到 62.86%。

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-keyphrase-2b) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) · [Hugging Face 模型卡](https://huggingface.co/leafiy/mia-keyphrase-2b)

## 一、先说结论

- **完整短语。** 在 2,453 个参考短语中，Mia 逐字命中 1,270 个，Chinese Decision Unified 0.8B 命中 624 个。
- **重点覆盖。** 每段取参考答案的前三个短语，合计 894 个。Mia 命中 **562 个**，比对照模型多 284 个。
- **独立盲评。** 在 288 段主题明确的材料上，Mia 和负责训练数据标注的模型平均每段都提取出 **4.70 个合格短语**。

## 二、抽取和排序怎么一起做

制作训练数据时，我们要求标注模型从原文中选择连续片段，保留完整的概念和专有名称，再按重要性降序排列。训练时只保留能够在原文中逐字找到的短语，将排好序的列表写入 JSON 的 `keyphrases` 字段。推理时按生成顺序读取，省去候选短语生成和二次排序两步。

一段材料里可能同时有地名、机构名、专业术语和政策措施。模型直接学习哪些短语最能概括这一段，调用方只需提交原文。

## 三、怎么用

从 [ModelScope](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) 下载权重和配置文件。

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
print(raw)
```

这段话的输出如下。

```json
{"keyphrases":["老旧小区改造","加装电梯","资金分摊"]}
```

## 四、和 Chinese Decision Unified 0.8B 的同题对照

我们在同一张 RTX 3080 上对比了 300 段中文材料。Luna 为其中 298 段给出非空参考答案，合计 2,453 个短语。两款模型每段最多返回 10 个短语。在每段内去重，逐字一致才算命中，最后汇总计算微平均 F1。

Mia 做过关键短语专项微调。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)。我们在 200 条开发样本上按精确匹配 F1 选择 `decision_shift`，八档中选中 −3，默认值为 0.75。我们还比较了单类和七类两种写法，开发集选出七类。

### 类型定义对 0.8B 的影响

最初我们只定义「关键短语」这一种类型，0.8B 命中 8 个。改为人名、地点、组织机构、产品或作品、专业术语、主题词、事件或措施七类，逐一写明定义，命中数提高到 247 个。再用开发集选出的偏移量，命中 **624 个**。

| 模型和设置 | 精确率 | 召回率 | 精确匹配 F1 | 参考前三覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Keyphrase 2B** | **53.16%** | **51.77%** | **52.46%** | **62.86%** |
| 0.8B，单类，默认偏移量 | 32.00% | 0.33% | 0.65% | 0.45% |
| 0.8B，七类，默认偏移量 | 23.96% | 10.07% | 14.18% | 13.76% |
| 0.8B，七类，开发集设置 | 21.07% | 25.44% | 23.05% | 31.10% |
| 0.8B，七类，开发集设置，切窗 | 20.42% | 24.70% | 22.36% | 29.08% |

最后一列统计每段参考答案排在前三位的短语，有多少出现在模型返回的完整列表中。共 894 个，Mia 命中 **562 个**，七类设置的 0.8B 命中 278 个。

切窗实验每个窗口 300 字，相邻窗口重叠 30 字，合并去重后按置信度取前 10 个。整段输入时，Mia 每秒处理 10.71 段，七类设置的 0.8B 每秒处理 15.27 段。两款模型都在同一张 RTX 3080 上用 BF16 推理。Mia 每批 16 条，0.8B 每批最多 16 条、6,144 个 token。预热后各计时一遍，计入分词、推理和结果解析。

### 为什么还要做一次盲评

我们让标注模型把前 150 段再标一遍。用第一遍作参考，第二遍逐字匹配的查准率为 67.7%，召回率为 64.5%。同一段材料里，有多个短语都适合入选。

于是我们请另一个大模型先读原文，独立列出核心短语。再将各模型的输出打乱、隐藏来源，交给它逐个评分。下表统计 288 段主题明确的材料，最后一列以评审自己列出的核心短语为准。

| 模型 | 平均每段合格短语数 | 合格率 | 核心短语覆盖率 |
| --- | ---: | ---: | ---: |
| **Mia Keyphrase 2B** | **4.70** | **58.0%** | **80.0%** |
| 标注模型 Luna | 4.70 | 57.2% | 80.5% |
| StructBERT 关键短语模型 | 1.03 | 17.3% | 47.5% |

## 五、训练数据和模型选择

材料来自中文文章、报告和评论集合，每个来源文件最多选取 3 段，训练和测试按文件分开。我们用 3,796 段做训练，200 段做开发。模型只在目标序列上计算交叉熵，LoRA 训练完成后直接合并到 BF16 权重。

我们在[选训练轮数](https://github.com/leafiy/mia/blob/main/reports/mia-keyphrase-2b/training-config.json)时遇到一个有意思的现象。第一轮开发集损失最低，只有 0.5914，第三轮升到 0.7617。但在这批留出材料上，[训练时记录的精确召回率](https://github.com/leafiy/mia/blob/main/reports/mia-keyphrase-2b/eval.json)从第一轮的 49.9% 提高到第三轮的 52.1%。我们据此发布了第三轮权重。上面的 RTX 3080 对照重新按 298 段非空参考答案计分，召回率为 51.77%。

## 六、长文怎么处理

长文先按段落切分，模型给出段内排序。需要计算在原文中的起止位置时，可以用返回的连续短语检索原文。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，生成模型 |
| 输入 | 一段不超过 500 字的材料，模板在 `final/keyphrase-config.json` |
| 训练 | 低秩适配（r=32），lr 1e-4，batch 8，3 轮，RTX 4090 上 439 秒，LoRA 已合并到发布权重 |
| 权重 | BF16，约 4.4 GB |
| 速度 | 单张 RTX 4090，每秒 16.6 段 |
| 依赖 | `torch>=2.14`，`transformers>=5.17` |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-keyphrase-2b) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
