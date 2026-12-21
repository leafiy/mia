# Mia 中文情感分析系列开源｜一份 2B 权重，六项情绪判断

## 开源预告

### Mia Pro 和 Mia J28H 即将开源

下一阶段，我们把训练重点放在中文里最难判断的一类表达上。说「差评」的人可能很满意，夸「效率真高」的人也可能在投诉。我们给 Mia J28H 出了 150 道这样的题，专门考它能不能听懂中文里的「阴阳怪气」。

**Mia J28H 候选版答对 141 道，准确率 94.0%。** Opus 和 Astra 是我们现在用的教师模型。实际试下来，碰上这类中文反话，J28H 跟 Opus、Astra 也能打得有来有回。

| 反讽样例 | J28H 判断 |
| --- | --- |
| 这客服效率真高，三天回了我一个“亲”。 | 负面 |
| 这家民宿差评，住了三天完全不想退房。 | 正面 |
| 这个游戏没救了，我已经连续玩了四十个小时。 | 正面 |

J28H 保留了 28 层全宽主干，约 119 亿参数。我们加入 10,893 条难句继续训练，又从小红书标题、正文、评论和微博中各选 30 条做人工盲评。120 条里，J28H 答对 **95 条**，其中 58 条正面全部识别正确。

**Mia Pro 仍然是 2B。** 我们用 97,887 条软标签重新训练，又把人工复核时归纳出的 8 条判断规则写进题目。149 条日常难句上，现版 Decider 答对 26 条，Pro 候选版答对 **97 条**，准确率从 17.4% 提高到 **65.1%**。

---

做中文情感分析，常常要先分正面、负面和中性，再从负面里区分愤怒、悲伤、恐惧等情绪。做情绪研究的同学还会再问一句，能不能给出每条文本的效价、唤醒度和支配度？

这次我们开源了 **Mia 系列的 6 个中文模型**。其中 Mia VAD 2B 用一份约 3.8 GB 的权重，同时做情感三分类、主导情绪识别和四项量表评分。一次调用返回六组概率，不生成文本。

加了五项任务，原来的三分类准确率会不会掉？**在同一批 5,372 条中文短文本上，单独训练的 Mia Decider 2B 准确率为 88.12%，联合训练的 Mia VAD 2B 为 88.16%。** 用同一份 VAD 权重，只问整体态度，准确率是 88.16%。六道题一起问，还是 88.16%。

[代码](https://github.com/leafiy/mia) · [训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [评测报告](https://github.com/leafiy/mia/blob/main/docs/report.md) · [评测数据](https://github.com/leafiy/mia/tree/main/data/eval) · [模型下载](#六个中文模型和下载地址) · [开源预告](#开源预告)

## 一、先说结论

- **情感三分类。** 我们训练了两个 2B 版本。Decider 直接计算候选项的概率，留出集准确率 **88.12%**。Qwen3.5 版采用线性分类头，中性召回率 **89.2%**，可以直接用 Transformers 加载。
- **多维情绪。** Mia VAD 在 CVAT 上的效价与人工评分的相关系数为 **0.843**。在 SMP2020-EWECT 的 4,998 条微博上，主导情绪分类准确率为 **71.1%**。
- **原文抽取。** 我们用同一张 RTX 3080 和同一批材料，对比了 Mia 和 Chinese Decision Unified 0.8B。按片段精确匹配计分，情感证据 F1 分别为 **58.46% 和 24.35%**，关键短语 F1 分别为 **52.46% 和 23.05%**。
- **批量推理。** 轻量版 Mia Laya 只有 322M 参数，权重约 1.3 GB。单张 RTX 4090、batch 64，处理 5,372 条短文本用时 2.72 秒，平均每秒 **1,977 条**。

## 二、Mia 做什么

我们按答案的形式把中文文本分析分成两类。

一类有固定的候选项。比如情感倾向只有三个选项，唤醒度有五个等级。这类任务直接算出各个选项的概率就够了。选择题取概率最高的选项，打分题还可以算出连续分值。

另一类要从原文里找答案。提取情感证据时，少一个「不」就可能把意思弄反。提取关键短语时，又希望保留完整的概念。我们为这两项任务分别微调了 Qwen3.5-2B，按约定的 JSON 格式输出原文片段。

### 六个中文模型和下载地址

六款模型分别发布，权重采用 [Apache-2.0](#许可) 许可。做三分类任选一个分类版本即可。需要同时判断整体态度和五项情绪指标时，只加载 VAD。

| 模型和代码 | 输入 | 输出 | 下载与模型卡 |
| --- | --- | --- | --- |
| [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 短文本和题目 | 负面、中性、正面概率 | [魔搭](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [HF](https://huggingface.co/leafiy/mia-decider-2b) |
| [Mia Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 短文本 | 三分类概率 | [魔搭](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) · [HF](https://huggingface.co/leafiy/mia-qwen3.5-2b) |
| [Mia Laya 322M](https://github.com/leafiy/mia/tree/main/models/mia-laya) | 短文本和题目 | 三分类概率 | [魔搭](https://modelscope.cn/models/leafiy2/mia-laya) · [HF](https://huggingface.co/leafiy/mia-laya) |
| [Mia VAD 2B](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) | 短文本和六道题 | 两项分类、四项评分 | [魔搭](https://modelscope.cn/models/leafiy2/mia-vad-2b) · [HF 模型卡](https://huggingface.co/leafiy/mia-vad-2b) |
| [Mia Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | 短文本和整体态度 | 最多 5 个片段及表达模式 | [魔搭](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [HF](https://huggingface.co/leafiy/mia-evidence-2b) |
| [Mia Keyphrase 2B](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | 500 字以内的段落 | 按重要性排序的最多 10 个短语 | [魔搭](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) · [HF 模型卡](https://huggingface.co/leafiy/mia-keyphrase-2b) |

## 三、同样是 2B，为什么做了两个三分类版本

我们既想让用户能改题目、改选项，又想让只做三分类的人用几行 Transformers 代码就能部署。两个版本用了相同的 76,112 条中文情感训练数据，区别在于模型怎样给出答案。

**Mia Decider 2B 读候选项的概率。** 我们基于 Mapika 的 decider-2b v11 继续训练，把分类问题和每个标签的定义写进 `questions.json`。题目固定时，多批文本可以复用同一份题面缓存。VAD 沿用了这种设计，把题目从一道扩展到六道。

**Mia Qwen3.5 2B 用线性分类头。** 我们保留了 Qwen3.5-2B 的 24 层文本主干，用最后一个有效 token 的隐状态做三分类。推理只需要 PyTorch 和 Transformers。在单张 RTX 4090 上，batch 64 的显存占用约 6.6 GiB。

## 四、怎么用

### 用 Mia VAD 2B 一次做六项判断

权重和六道题的定义一起放在 [ModelScope](https://modelscope.cn/models/leafiy2/mia-vad-2b)。下面的代码用四条短文本演示批量推理。

```bash
pip install torch "transformers>=5" "decider-ai>=1.4" modelscope
modelscope download --model leafiy2/mia-vad-2b --local_dir mia-vad-2b
(cd mia-vad-2b && sha256sum -c final.sha256)
```

```python
import json
from decider.infer import Decider
from decider.schema_engine import SchemaEngine

d = Decider("mia-vad-2b/final")
d._se = SchemaEngine(d.eng, use_graphs=False, chat=d.chat)
with open("mia-vad-2b/questions.json", encoding="utf-8") as f:
    questions = json.load(f)
texts = ["我要投诉到底", "算了，反正也没人管", "气死我了", "有点失望"]

def score(answers, key, offset=0):
    probs = answers[key]["probabilities"]
    return round(sum(int(k) * p for k, p in probs.items()) - offset, 1)

for text, result in zip(texts, d.schema(questions).batch(texts)):
    a = result["answers"]
    emotion = a["emotion"]["probabilities"]
    print(text, {
        "整体态度": a["sentiment"]["choice"],
        "效价": score(a, "valence", 3),
        "唤醒度": score(a, "arousal"),
        "支配度": score(a, "dominance"),
        "主导情绪": max(emotion, key=emotion.get),
        "强度": score(a, "intensity"),
    })
```

整体态度和主导情绪是选择题，取概率最大的选项。其余四道题按等级打分，我们用各档的概率加权计算平均分。效价原有 0 到 6 共七档，代码里将平均分减去 3，使中性对应 0。

从六项输出里取两项来看，支配度反映作者觉得自己能否掌控局面，唤醒度反映情绪的激动程度。

| 输入文本 | 量表 | 得分（满分 4） |
| --- | --- | ---: |
| 我要投诉到底 | 支配度 | 3.5 |
| 算了，反正也没人管 | 支配度 | 1.2 |
| 气死我了 | 唤醒度 | 3.0 |
| 有点失望 | 唤醒度 | 1.0 |

## 五、整体判为中性，怎样提取里面的正负评价

三分类标注时，我们把褒贬并存且难分主次的文本归入中性。做观点抽取时，这部分文本反而很有用。

以「风景是真的好，但景区管理太差了，排队排了两个小时。」为例。[Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) 给出的整体态度是中性。我们把原文和分类结果一起传给 [Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)，得到三个片段。

| 原文片段 `word` | 对整句的贡献 `contribution` |
| --- | --- |
| 风景是真的好 | 积极 |
| 管理太差了 | 消极 |
| 排队排了两个小时 | 消极 |

Evidence 分别标注词语本身的极性和它在句中的贡献方向。要找出可能褒贬并存的文本，可以筛选 `contribution` 同时包含「积极」和「消极」的结果。

<details>
<summary>展开查看 Decider 和 Evidence 的完整调用代码</summary>

```bash
pip install "torch>=2.14" "transformers>=5.17" "decider-ai>=1.4" modelscope
modelscope download --model leafiy2/mia-decider-2b --local_dir mia-decider-2b
(cd mia-decider-2b && sha256sum -c final.sha256)
modelscope download --model leafiy2/mia-evidence-2b --local_dir mia-evidence-2b
(cd mia-evidence-2b && sha256sum -c final.sha256)
```

```python
import json
from decider.infer import Decider

model = Decider("mia-decider-2b/final")
with open("mia-decider-2b/questions.json", encoding="utf-8") as f:
    questions = json.load(f)
schema = model.schema(questions)

texts = ["风景是真的好，但景区管理太差了，排队排了两个小时。"]
results = schema.batch(texts)
for text, result in zip(texts, results):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

final = 'mia-evidence-2b/final'
tok = AutoTokenizer.from_pretrained(final)
tok.padding_side = 'left'
extractor = Qwen3_5ForConditionalGeneration.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(final + '/evidence-config.json', encoding='utf-8'))

text = texts[0]
label = results[0]["answers"]["sentiment"]["choice"]
sentiment = {"正面": "积极", "负面": "消极", "中性": "中性"}[label]
msg = [{'role': 'user', 'content': cfg['user_template'].format(text=text, sentiment=sentiment)}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors='pt', add_special_tokens=False).to('cuda')
out = extractor.generate(**enc, max_new_tokens=cfg['max_new_tokens'], do_sample=False, eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'))
print(tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True))
```

</details>

## 六、评测结果

### 情感三分类

[留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)有 5,372 条中文短文本。我们按来源批次划分训练集和留出集，用大模型重新标注。留出集中负面 893 条，中性 2,612 条，正面 1,867 条。

另有一套行业测试集，包含 30 个行业、5 种文体的 900 条模板句，三类情感各 300 条。下表最后一列来自行业测试集，其余指标来自留出集。ECE 衡量预测置信度与实际准确率的差距，越小越好。

| 三分类模型 | 准确率 | Macro-F1 | 中性召回率 | ECE | 行业模板句准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mia Decider 2B | **88.12%** | **87.05%** | 87.6% | **0.0102** | 94.00% |
| Mia Qwen3.5 2B | 87.10% | 85.64% | **89.2%** | 0.0159 | **94.11%** |
| Mia Laya 322M | 81.72% | 80.28% | 77.0% | 0.0357 | 93.67% |

在留出集上，我们还抽取了 600 条电商评论、社交帖子和文章片段，按相同的三分类定义比较。**Mia Decider 答对 543 条（90.5%）**，Claude Sonnet 和 Luna 分别答对 533 条和 532 条。

### 批量推理速度

三个分类版本在同一张 RTX 4090 上处理全部 5,372 条留出文本，每批 64 条。

| 模型 | 5,372 条用时 | 每秒处理条数 |
| --- | ---: | ---: |
| Mia Decider 2B | 14.31 秒 | 375 |
| Mia Qwen3.5 2B | 8.59 秒 | 626 |
| Mia Laya 322M | **2.72 秒** | **1,977** |

### 联合训练后，三分类的表现怎么样

先比较分别训练的 Decider 和 VAD，再固定 VAD 权重，只改变推理时提交的题目数量。三组都只看整体态度这一题。

| 模型 | 一次提交的问题 | 三分类准确率 | Macro-F1 | ECE |
| --- | --- | ---: | ---: | ---: |
| Mia Decider 2B | 整体态度 | 88.12% | 87.05% | 0.0102 |
| Mia VAD 2B | 整体态度 | **88.16%** | 87.01% | 0.0117 |
| Mia VAD 2B | 全部六题 | **88.16%** | 87.02% | 0.0106 |

Decider 答对 4,734 条，VAD 六题一起推理时答对 4,736 条。两者只差 2 条。加上五道情绪题后，三分类准确率和 Macro-F1 都保持在原来的水平。

### 多维情绪的公开评测

CVAT 用人工评分衡量情绪，SMP2020-EWECT 用微博情绪类别做分类。两套语料都没有参与训练和模型选择。

| 评测任务 | Decider 2B 零样本 | VAD 2B |
| --- | ---: | ---: |
| CVAT 效价，Pearson r | 0.857 | 0.843 |
| CVAT 唤醒度，Pearson r | 0.522 | **0.549** |
| SMP2020-EWECT 准确率 | 69.6% | **71.1%** |
| SMP2020-EWECT Macro-F1 | 62.8% | **69.8%** |
| SMP2020-EWECT 惊讶类 F1 | 25.4% | **56.1%** |

### 情感证据和关键短语

这两项对照都在 RTX 3080 上完成。Mia 按 Luna 的标注规范做了专项微调。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)，我们为两项任务各取 200 条开发样本选择抽取设置。每条文本内去重，预测片段与参考答案逐字一致才算命中，再汇总计算微平均 F1。

| 任务 | 模型 | 精确率 | 召回率 | 精确匹配 F1 |
| --- | --- | ---: | ---: | ---: |
| 情感证据，400 条 | [Mia Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | **59.18%** | **57.75%** | **58.46%** |
| 情感证据，400 条 | Chinese Decision Unified 0.8B | 20.71% | 29.54% | 24.35% |
| 关键短语，298 段 | [Mia Keyphrase 2B](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | **53.16%** | **51.77%** | **52.46%** |
| 关键短语，298 段 | Chinese Decision Unified 0.8B | 21.07% | 25.44% | 23.05% |

情感证据共有 826 个参考片段。进一步要求片段对整句的贡献方向也正确，Mia 和 0.8B 的 F1 分别为 **51.96% 和 14.17%**。Mia 的输入包含 Decider 预测的整体态度。把这个结果也提供给 0.8B 后，它的含方向 F1 提高到 16.66%。

关键短语一共处理 300 段材料，按 298 段有参考答案的材料计分。每段最多提取 10 个短语。只看参考答案排在前三位的 894 个短语，Mia 命中 **562 个**，0.8B 命中 **278 个**。

## 七、训练背后的两个取舍

### 同一份 Decider 权重，从每秒 129 条到 375 条

我们最初把原文放在题目前面。分类一条十几个字的短评，往往还得再算一遍比原文更长的题目和三个选项的定义。

训练时，我们在一半样本中采用了题目在前、原文在后的顺序。这样一来，推理时就能先计算一次固定题面的前缀，再让后续各批文本复用这份缓存。我们用同一张 RTX 4090、batch 64 跑完 5,372 条留出文本，记录了两种推理方式的用时。

| 输入顺序与推理设置 | 用时 | 每秒条数 | 三分类准确率 |
| --- | ---: | ---: | ---: |
| [原文在前，逐批计算](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/state-first-throughput.json) | 41.76 秒 | 129 | 87.62% |
| [题目在前，缓存题面，启用 CUDA Graphs](https://github.com/leafiy/mia/blob/main/reports/mia-decider-2b/throughput.json) | **14.31 秒** | **375** | 88.12% |

### VAD 的两道选择题为什么分别做温度校准

整体态度是三选一，主导情绪是七选一。在 VAD 的题目配置里，两者都叫 `choice`。我们最初按题型统一拟合温度，结果三分类的预期校准误差（ECE）从 0.010 升到了 0.043。

后来我们给整体态度和主导情绪分别拟合温度，得到 1.04 和 1.2。四道打分题共用 0.88。六题一起推理时，三分类 ECE 为 0.0106。

## 八、数据和训练配方

中文情感分类语料来自 1,672 个来源批次，共 570,684 行。我们按批次切分，清洗后保留 5 到 100 字的文本。每批最多抽取 100 条，最后用大模型重新标注了 92,724 条。

虽然最终只做三分类，我们在标注时给了五个选项。在正面、中性、负面之外，单列「褒贬混合」和「无法判断」。语义不足、无法判断的样本直接剔除。3,502 条褒贬混合的训练样本，在 Decider 和 Qwen3.5 版里归入中性。Laya 训练时去掉了这部分。

| 模型 | 训练数据 | 训练方式 |
| --- | --- | --- |
| Decider | 76,112 条情感文本，13,432 条通用决策题 | 1 轮，466 步 |
| Qwen3.5 | 76,112 条情感文本 | 全量微调 2 轮 |
| Laya | 72,610 条情感文本 | 类别加权交叉熵，3 轮 |
| VAD | 76,112 条三分类样本，48,578 条多任务样本，22,004 条通用题 | 按题目计算损失，跳过缺失标签，1 轮 |
| Evidence | 3,800 条训练，200 条开发 | LoRA，秩 32，3 轮 |
| Keyphrase | 3,796 段训练，200 段开发 | LoRA，秩 32，3 轮 |

VAD 新增了 42,000 条多任务原文。我们对稀有情绪做了重复采样，得到表中的 48,578 条训练样本。两款抽取模型的 LoRA 都已经合并到发布权重中。

## 九、使用范围

三分类的训练单位是短文本。长文章里有多个评价对象时，建议按句或按段分别判断。VAD 的效价描述作者表达的态度，客观转述一件负面事件也可以是中性。

Evidence 每条最多输出 5 个片段。Keyphrase 每段最多输入 500 字，输出的短语按段内重要性排序。两款抽取模型都使用生成式解码，业务上需要字符位置时，可以用返回的短语在原文中定位。

## 十、怎么选

| 任务 | 推荐模型 |
| --- | --- |
| 情感三分类，还想自定义题目和候选项 | [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) |
| 用 Transformers 部署，重点关注中性召回 | [Mia Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) |
| 大批量短文本离线标注，优先考虑速度 | [Mia Laya 322M](https://github.com/leafiy/mia/tree/main/models/mia-laya) |
| 同时做情感分类、情绪识别和量表评分 | [Mia VAD 2B](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) |
| 找出支撑整体判断的原文片段，识别否定、转折和反讽 | [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) + [Mia Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) |
| 从中文段落中提取并排序关键短语 | [Mia Keyphrase 2B](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) |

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

Mia includes six Chinese models for sentiment classification, emotion scoring, evidence extraction and keyphrase extraction. [Mia VAD 2B](models/mia-vad-2b/README.md) answers six questions per text with one set of weights. Its three-way sentiment accuracy is 88.16% on 5,372 held-out texts, compared with 88.12% for the dedicated [Mia Decider 2B](models/mia-decider-2b/README.md).

[Download the Chinese models](#六个中文模型和下载地址) · [English models](#英文模型) · [Quick start](#四怎么用) · [Evaluation data](data/eval/)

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
- `mia-decider-2b` 和 `mia-vad-2b` 基于 [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b)（Apache-2.0，独立项目，与 TypeSafe AI 无关，底座 Qwen3.5-2B-Base），训练时混入的回放题来自 decider 仓库的 `teacher_data/`（同一许可）。`mia-qwen3.5-2b`、`mia-evidence-2b`、`mia-keyphrase-2b` 基于 Qwen3.5-2B（Apache-2.0）。`mia-laya` 基于 convaiinnovations/laya-multilingual（Apache-2.0），编码器为 jhu-clsp/mmBERT-base。Kev 与 CLM（均为 Apache-2.0）只用于对照，没有进入任何发布权重。
- `mia-punctuation-en-140m` 基于 [Horizon-Labs/punctuation-restoration-small](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)（Apache-2.0，编码器为 jhu-clsp/mmBERT-small，MIT），两者的声明见模型目录下的 `NOTICE`。训练文本来自英文维基百科（CC BY-SA 4.0）、FineWeb 与 FineWeb-Edu（ODC-By 1.0）。
- `mia-vad-2b` 评测用的 CVAT 与 SMP2020-EWECT 不在本仓库里，请按各自发布方的条款下载使用。
- `mia-punctuation-en-140m` 评测用的 BEA-2019 W&I+LOCNESS 不在本仓库里，请按发布方的条款下载使用。
- 四个英文版各从对应的中文模型接着训，底座同中文版。`mia-sentiment-en-2b`、`mia-vad-en-2b` 经 decider-2b，`mia-evidence-en-2b`、`mia-keyphrase-en-2b` 经 Qwen3.5-2B。训练和评测用到的公开语料（见各模型卡）不在本仓库里，请按各自发布方的条款下载使用。
- 本仓库的代码、报告与评测数据的许可待定。

## 致谢

Laya（convaiinnovations）、Horizon Labs、Qwen 团队、jhu-clsp 的 mmBERT、decider（Mapika）、Kev（jaredpalmer）、CLM（Contrastive-LM），以及 ChnSentiCorp、online_shopping_10_cats、eprstmt、weibo_senti_100k、DMSC、CVAT（Chinese EmoBank）、SMP2020-EWECT、BEA-2019 W&I+LOCNESS、Wikipedia、FineWeb，以及英文版用到的 DynaSent、TweetEval、Amazon Reviews 2023、GoEmotions、Tweet Sentiment Extraction、Yelp reviews、SemEval-2018 Task 1、Movie Rationales、ASTE-V2、SST-5、EmoBank、Financial PhraseBank、OpenKP、KP20k、KPTimes、Inspec、SemEval-2017 Task 10 这几个公开数据集的整理者。
