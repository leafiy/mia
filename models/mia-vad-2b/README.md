---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
base_model: Mapika/decider-2b
tags:
- emotion-recognition
- emotion-classification
- emotion-analysis
- sentiment-analysis
- valence-arousal-dominance
- vad
- chinese
- 情绪识别
- 情绪分析
- 情感分析
- 多维情感分析
- 中文情感分析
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
- pearsonr
---

# Mia VAD 2B 发布｜一份权重，六项中文情绪判断

做情感三分类时，我们通常只关心作者的态度偏向哪一边。做情绪研究，还要区分愤怒和悲伤，比较唤醒程度、掌控感和情绪强度。我们把情感三分类和五项情绪任务放在同一个 2B 决策模型里，**一份约 3.8 GB 的 BF16 权重，一次调用返回六组概率**。

增加五项情绪任务后，5,372 条留出文本上的三分类准确率为 **88.16%**。单独训练的 Mia Decider 2B 是 88.12%。

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-vad-2b) · [Hugging Face 模型卡](https://huggingface.co/leafiy/mia-vad-2b)

## 一、先说结论

- **三分类保持稳定。** 固定 VAD 权重，只输入整体态度一道题，和同时输入全部六道题，三分类准确率都是 88.16%。
- **连续量表。** 在人工打分的 CVAT 上，2,931 句中文的效价相关系数为 0.843，唤醒度相关系数为 0.549。
- **情绪分类。** 在 SMP2020-EWECT 的 4,998 条微博上，主导情绪准确率为 71.1%，Macro-F1 为 69.8%。

## 二、六道题怎样定义

底座是 Mapika 的 decider-2b v11。我们保留了 Mia Decider 的整体态度题，包括题目和三个选项的定义。新增的五道题共享同一套模型参数。训练和推理都使用模型目录里的 `questions.json`。

| 任务 | 字段 | 输出 |
| --- | --- | --- |
| 整体态度 | `sentiment` | 负面、中性、正面 |
| 效价 | `valence` | −3 到 +3，从不愉快到愉快 |
| 唤醒度 | `arousal` | 0 到 4，从平静到激动 |
| 支配度 | `dominance` | 0 到 4，从无力到能掌控局面 |
| 主导情绪 | `emotion` | 喜悦、愤怒、悲伤、恐惧、惊讶、厌恶、无明显情绪 |
| 情绪强度 | `intensity` | 0 到 3 |

VAD 分别代表 Valence（效价）、Arousal（唤醒度）和 Dominance（支配度）。同样表达不满，觉得自己有能力改变现状和感到无能为力，主要区别就在第三个维度。

## 三、怎么用

从 [ModelScope](https://modelscope.cn/models/leafiy2/mia-vad-2b) 下载权重和配置文件。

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

支配度描述作者对局面的掌控感，唤醒度描述激动程度。以下是示例中两道量表题的输出，保留一位小数。

| 输入文本 | 量表 | 得分（满分 4） |
| --- | --- | ---: |
| 我要投诉到底 | 支配度 | 3.5 |
| 算了，反正也没人管 | 支配度 | 1.2 |
| 气死我了 | 唤醒度 | 3.0 |
| 有点失望 | 唤醒度 | 1.0 |

示例关闭了 CUDA Graphs，避免批量处理不同长度的文本时，为六道题的不同长度组合反复分配缓存。六道题通过一次调用提交，推理时每道题占一行。

## 四、评测结果

### 增加五项情绪任务后，三分类还能保持吗

[留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)有 5,372 条中文短文本。我们按来源批次划分训练集和留出集，用大模型重新标注。留出集中负面 893 条，中性 2,612 条，正面 1,867 条。

我们做了两组对照。首先比较单独训练的 Decider 和联合训练的 VAD。然后固定 VAD 权重，比较只提交整体态度和一次提交全部六道题的结果。

| 模型 | 一次提交的问题 | 三分类准确率 | Macro-F1 | ECE |
| --- | --- | ---: | ---: | ---: |
| Mia Decider 2B | 整体态度 | 88.12% | 87.05% | 0.0102 |
| Mia VAD 2B | 整体态度 | **88.16%** | 87.01% | 0.0117 |
| Mia VAD 2B | 全部六题 | **88.16%** | 87.02% | 0.0106 |

单独训练的 Decider 答对 4,734 条。换成 VAD，无论单题还是六题，都答对 4,736 条。

### CVAT 和 SMP2020-EWECT

| 指标 | `mia-vad-2b` | `mia-decider-2b` 零样本 |
| --- | ---: | ---: |
| CVAT 2,931 句，效价 r | 0.843 | **0.857** |
| CVAT，唤醒度 r | **0.549** | 0.522 |
| CVAT 新闻 1,471 句，效价 r | 0.791 | **0.826** |
| SMP2020-EWECT 微博 4,998 条，准确率 | **0.711** | 0.696 |
| SMP2020-EWECT，Macro-F1 | **0.698** | 0.628 |
| SMP2020-EWECT，惊讶 F1 | 0.561 | 0.254 |

CVAT 用 1 到 9 分记录人工评分。表里的 Pearson 相关系数 r 用各档分数的概率加权平均值与人工评分计算，温度为 1。SMP2020-EWECT 没有厌恶类，预测为厌恶计错。这两套题均未参与训练和模型选择。

[六项分数与标注规范](https://github.com/leafiy/mia/blob/main/models/mia-vad-2b/rubric.md) · [完整评测](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b)

## 五、怎样联合训练只有部分标签的数据

原有的 76,112 条三分类样本只标了整体态度。我们又整理了 42,000 条中文短文本，按六道题的定义标注。对稀有情绪重复采样后，多任务样本共 48,578 条。

同一条原文可以只参与其中几道题的训练。以主导情绪为例，两个标注模型的判断一致时，我们才对这道题计算损失。其余有效标签仍然参与训练。再混入 22,004 条通用决策题，一轮共训练 146,694 条。

### VAD 的两道选择题为什么分别做温度校准

整体态度是三选一，主导情绪是七选一。在 VAD 的题目配置里，两者都叫 `choice`。我们最初按题型统一拟合温度，结果三分类的预期校准误差（ECE）从 0.010 升到了 0.043。

后来我们给整体态度和主导情绪分别拟合温度，得到 1.04 和 1.2。四道打分题共用 0.88。六题一起推理时，三分类 ECE 为 0.0106。

代码取概率最大的情绪类别，温度不改变这个选择。需要主导情绪七个选项的校准概率时，将返回的每个概率取 `1.04 / 1.2` 次幂，再除以七个结果之和。

## 六、怎么选

同时做三分类和情绪量化时，直接加载 VAD 即可。分析新闻、公告等材料时，效价按作者表达的态度判断。要进一步定位支持整句判断的词语，可以继续调用 [Mia Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（Hub revision `533964da`），Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段 |
| 参数量 | 1,882M |
| 题目 | `questions.json`，六道题，`sentiment`、`emotion` 是选择题，`valence`、`arousal`、`dominance`、`intensity` 是打分题。训练和推理用的是同一份 |
| 温度 | 三分类 1.04，打分题 0.88，主导情绪 1.2 |
| 权重 | `final/model.safetensors`，BF16，约 3.8 GB。`final/decider_config.json` 存温度和训练记录 |
| 新文本的标签 | 三个大模型按同一份口径标注、复核和定向纠正。主导情绪取两个标注模型一致的标签，三分类取与 Mia Decider 预测一致的标签 |
| 训练 | decider 的 `python -m decider.train`，1 轮 1,569 步，每步 32,768 token，lr 8e-6，warmup 180，RTX 4090 约 2 小时 |
| 通用判断 | 两组英文留出题的准确率分别为 93.2%（自定义题）和 93.2%（路由题） |
| 速度 | 单张 RTX 4090，BF16，batch 32，启用 CUDA Graphs，六题一起推理时每秒处理 67 条文本 |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4`（训练与评测用 1.5.0） |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

## 即将开源的情感模型

**Mia Pro** 仍然是 2B。我们用 97,887 条软标签重训，把人工复核时总结的 8 条判断规则写进题目。149 条日常难句，Pro 候选版答对 **97 条**，比现版 Decider 多答对 71 条。

**Mia J28H** 保留了 28 层全宽主干，约 119 亿参数。加入 10,893 条难句继续训练后，候选版在 150 道「阴阳怪气」专项题上答对 **141 道，准确率 94.0%**。120 条社交媒体文本的人工盲评中，它答对 95 条，58 条正面全部识别正确。

我们现在用 Opus 和 Astra 做教师模型。碰到中文里的反话，J28H 跟这两位老师也能打得有来有回。[看专项样例和两款候选版的训练成绩](https://github.com/leafiy/mia#开源预告)

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
