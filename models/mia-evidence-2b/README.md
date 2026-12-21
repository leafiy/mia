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

# Mia Evidence 2B 发布｜中文情感证据抽取与表达模式识别

情感分类返回一条文本的整体态度。做观点分析，还需要定位原文里的评价片段，区分每个片段表达的褒贬，并判断否定、反讽、转折对整句话的影响。

我们在 Qwen3.5-2B 上训练了 Mia Evidence。输入原文和整体态度，输出最多 5 个依据片段及整句表达模式。**在同一批 400 条中文短文本上，Mia Evidence 的片段精确匹配 F1 为 58.46%，Chinese Decision Unified 0.8B 为 24.35%。**

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-evidence-2b) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [Hugging Face 权重](https://huggingface.co/leafiy/mia-evidence-2b)

## 一、先说结论

- 826 个参考片段中，Mia 逐字命中 **477 个**，Chinese Decision Unified 0.8B 命中 244 个。
- 进一步要求片段和情感贡献方向都一致，两款模型的 F1 分别为 **51.96% 和 14.17%**。
- 识别正负评价并存的文本，可以直接利用片段的贡献方向。Mia 标记 21 条，命中 16 条。对照模型标记 117 条，命中 17 条。

## 二、为什么要同时标注词语极性和贡献方向

一个褒义词出现在否定结构里，对整句可能起消极作用。我们把词语本身的极性和它在当前语境中的贡献分开标注，同时训练模型识别 12 类表达模式。

例如「并不满意」里，「满意」本身是褒义词，前面的否定改变了它对整句的作用。模型把这两层信息分别写进 `reason.polarity` 和 `contribution`。

| 字段 | 含义 |
| --- | --- |
| `evidence[].word` | 承载评价的原文片段 |
| `evidence[].reason.tag` | 词语类别 |
| `evidence[].reason.polarity` | 词语本身的极性 |
| `evidence[].contribution` | 片段在当前语境中对整句的贡献方向 |
| `logic.pattern` | 整句表达模式 |
| `logic.negation`、`logic.pivot` | 否定标记和触发短语 |

## 三、怎么用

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

上游使用 Mia Decider 时，把「正面」映射为「积极」，把「负面」映射为「消极」，中性保持不变。示例输入的整句判断为中性，Evidence 返回的三个依据片段如下。

| 原文片段 `word` | 对整句的贡献 `contribution` |
| --- | --- |
| 风景是真的好 | 积极 |
| 管理太差了 | 消极 |
| 排队排了两个小时 | 消极 |

[Decider 和 Evidence 的完整调用示例](https://github.com/leafiy/mia#五整体判为中性怎样提取里面的正负评价)

## 四、和 Chinese Decision Unified 0.8B 的同题对照

400 条测试文本由 Luna 标注，共 826 个参考片段。Mia 做过情感证据专项微调，输入包含 Decider 预测的整体态度。对照模型使用积极、消极和中性三类贡献定义。每条文本最多保留 5 个片段。

[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)。我们在 200 条开发样本上按精确匹配 F1 选择 `decision_shift`，八档中选中 −3，默认值为 0.75。

对每条文本去重后，预测片段与参考片段逐字相同算一次命中。我们合计命中数、预测数和参考数，计算微平均 F1。最后一列还要求片段的贡献方向一致。

| 模型和设置 | 精确率 | 召回率 | 精确匹配 F1 | 含方向 F1 |
| --- | ---: | ---: | ---: | ---: |
| **Mia Evidence 2B** | **59.18%** | **57.75%** | **58.46%** | **51.96%** |
| 0.8B，默认偏移量 | 41.67% | 4.84% | 8.68% | 6.07% |
| 0.8B，开发集设置 | 20.71% | 29.54% | 24.35% | 14.17% |
| 0.8B，开发集设置，另给整体态度 | 22.22% | 22.03% | 22.13% | 16.66% |

把 Decider 的整体态度也传给 0.8B，含方向 F1 从 14.17% 提高到了 16.66%。片段精确匹配 F1 最高的一组仍是只输入原文和三类定义，达到 24.35%。

### 褒贬并存的文本能找出多少

我们用同一条规则生成复核名单。只要一句话里同时出现积极和消极贡献，就列入名单。参考答案中符合这个条件的有 30 条。

| 模型 | 列入复核 | 命中 | 误报 | 漏掉 |
| --- | ---: | ---: | ---: | ---: |
| Mia Evidence 2B | **21** | 16 | **5** | 14 |
| 0.8B，开发集设置 | 117 | 17 | 100 | 13 |

用 Mia Evidence 少命中 1 条，需要人工复核的文本少了 **96 条**。

### 推理速度

两款模型都在同一张 RTX 3080 上用 BF16 推理。Mia 每批 32 条，0.8B 每批最多 16 条、6,144 个 token。预热后各计时一遍，计入分词、推理和结果解析。Mia 每秒处理 7.54 条，同时生成词语类别、极性和表达模式。0.8B 每秒处理 62.33 条，两组偏移量共用一次前向计算。Mia 的计时从已有整体态度开始。

## 五、从逐项判断到直接生成原文片段

我们最初试过把抽取改写成选择题。先生成候选短语，再让决策模型逐个判断是否为情感依据。候选集合能覆盖 91.2% 的参考词，但每条原文平均有 51.9 个候选，加上题面共约 12,500 个输入 token，每秒只能处理 0.9 条。

发布版直接生成结构化结果。我们在文本主干的 186 个线性层上训练秩为 32 的 LoRA，可训练参数约 3,300 万，训练结束后把增量合回权重。单张 RTX 4090 上，batch 32，平均每秒处理约 15 条。

## 六、训练数据与使用建议

训练样本从 Mia 的分类训练集中抽取，负面和正面各 1,400 条，中性 1,200 条。Luna 标注后，3,800 条用于训练，200 条用于开发。400 条测试文本另从留出集抽取。

要做整句分类，可以直接调用 [Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b)。要分析否定、反讽或转折，保留每个片段的 `contribution` 和整句的 `logic`。我们在[分项评测](https://github.com/leafiy/mia/blob/main/reports/mia-evidence-2b/eval.json)里另外统计了词语标签、表达模式和片段部分重叠时的结果。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，生成模型 |
| 输入 | 文本 + 整体态度（积极 / 消极 / 中性），模板和标签表在 `final/evidence-config.json` |
| 训练 | 低秩适配（r=32，文本主干的 186 个线性层），lr 1e-4，3 轮，RTX 4090 上 219 秒，共 714 步，LoRA 已合并到发布权重 |
| 权重 | BF16，约 4.4 GB |
| 依赖 | `torch>=2.14`，`transformers>=5.17` |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-evidence-2b) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

[情感模型开源预告](https://github.com/leafiy/mia#开源预告) · Mia J28H 在 150 道「阴阳怪气」专项题上答对了 **141 道**。

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
