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

# Mia VAD 2B｜「我要投诉到底」和「算了，反正也没人管」差在哪儿

两位顾客都不满意。要做回访，我更想先联系说「算了」的那一位。

在情绪研究里，一个人觉得自己还能不能左右局面，可以用支配度来衡量。满分 4 分，Mia VAD 给「我要投诉到底」打了 **3.5 分**，给「算了，反正也没人管」打了 **1.2 分**。

如果关心顾客说这话时有多激动，同一次调用还能拿到唤醒度。「气死我了」是 **3.0 分**，「有点失望」只有 **1.0 分**。

[ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-vad-2b) · [Hugging Face 模型卡](https://huggingface.co/leafiy/mia-vad-2b) · [GitHub](https://github.com/leafiy/mia) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b) · Apache-2.0

## 一份约 3.8 GB 的权重，一次调用回答六道题

| 想从评论里知道什么 | 输出 | 取值 |
| --- | --- | --- |
| 整体在夸还是在批评 | 整体态度 | 负面、中性、正面 |
| 说话的人有多愉快 | 效价 | −3 到 +3，0 居中 |
| 情绪有多激动 | 唤醒度 | 0 到 4 |
| 觉得自己有多少主动权 | 支配度 | 0 到 4 |
| 哪种情绪占主导 | 主导情绪 | 喜悦、愤怒、悲伤、恐惧、惊讶、厌恶、无明显情绪 |
| 这种情绪有多强 | 强度 | 0 到 3 |

在 CVAT 的 2,931 句中文上，Mia VAD 的效价与人工评分的相关系数为 **0.843**。在 SMP2020-EWECT 的 4,998 条微博上，主导情绪分类准确率为 **71.1%**。

## 快速开始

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

示例把效价从 0 到 6 平移到 −3 到 +3，其他量表保留原来的分数。批量处理不同长度的文本时，示例关闭了 CUDA Graphs，避免为六道题的不同长度组合反复分配缓存。

## 增加五道情绪题后，三分类准确率 88.16%

我们保留了 76,112 条标有正面、中性和负面的训练数据，又加入 42,000 条六道题都有标注的新文本。碰到只有一道题有答案的旧样本，就只训练那一道。

同一批 5,372 条短文本，Mia Decider 判对 4,734 条，Mia VAD 判对 **4,736 条**。三分类准确率分别为 88.12% 和 88.16%。

### 让同一份权重用好两种温度

整体态度和主导情绪都是选择题。我们试过给它们共用一个温度，结果三分类的预期校准误差从 0.010 升到了 0.043。最后为两道题分别选了 1.04 和 1.2。

代码里直接取主导情绪中分数最高的一类。需要七类情绪各自的概率时，把返回的每个概率取 `1.04 / 1.2` 次幂，再除以七项之和。打分题用各档概率的加权平均，只有效价需要减去 3。

## 公开情绪评测

| 指标 | `mia-vad-2b` | `mia-decider-2b` 零样本 |
| --- | ---: | ---: |
| CVAT 2,931 句，效价 r | 0.843 | **0.857** |
| CVAT，唤醒度 r | **0.549** | 0.522 |
| CVAT 新闻 1,471 句，效价 r | 0.791 | **0.826** |
| SMP2020-EWECT 微博 4,998 条，准确率 | **0.711** | 0.696 |
| SMP2020-EWECT，Macro-F1 | **0.698** | 0.628 |
| SMP2020-EWECT，惊讶 F1 | 0.561 | 0.254 |

CVAT 用 1 到 9 分记录人工评分。表里的相关系数 r 用各档概率的期望计算，温度为 1。SMP2020-EWECT 没有厌恶类，预测为厌恶计错。这两套题均未参与训练和模型选择。

[六项分数与标注规范](https://github.com/leafiy/mia/blob/main/models/mia-vad-2b/rubric.md) · [完整评测](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b)

[开源预告 · Mia Pro 和 Mia J28H](https://github.com/leafiy/mia#即将开源的-mia-j28h-和-mia-pro)　J28H 在 150 道「阴阳怪气」题里判对了 **141 道**。

## 模型和训练数据

| 项目 | 说明 |
| --- | --- |
| 底座 | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（Hub revision `533964da`），Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段 |
| 参数量 | 1,882M |
| 题目 | `questions.json`，六道题，`sentiment`、`emotion` 是选择题，`valence`、`arousal`、`dominance`、`intensity` 是打分题。训练和推理用的是同一份 |
| 温度 | 三分类 1.04，打分题 0.88，主导情绪 1.2 |
| 权重 | `final/model.safetensors`，bf16，约 3.8G。`final/decider_config.json` 存温度和训练记录 |
| 训练数据 | Mia 的 76,112 条三分类数据。42,000 条带六项标签的新中文短文本（社媒、电商、文学、医疗等），稀有情绪重复后 48,578 条。decider 自带的通用决策题 22,004 条（15%） |
| 新文本的标签 | 三个大模型按同一份口径标注、复核和定向纠正。主导情绪两家一致才学，三分类只学与 mia-decider-2b 一致的 |
| 训练 | decider 的 `python -m decider.train`，1 轮 1,569 步，每步 32,768 token，lr 8e-6，warmup 180，RTX 4090 约 2 小时 |
| 通用判断 | decider 的两组英文留出题，自定义题 0.932、路由题 0.932（mia-decider-2b 0.935 / 0.927） |
| 速度 | RTX 4090，bf16，batch 32，CUDA 图，67 条/秒（每道题一行，六道题算六行） |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4`（训练与评测用 1.5.0） |
| 许可 | Apache-2.0 |

[训练过程](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项成绩](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b) · [全部六款中文模型](https://github.com/leafiy/mia#六个中文模型和下载地址)

Six emotion scores in one call, including valence, arousal and dominance.

## 引用

```bibtex
@misc{mia2026,
  title  = {Mia: Chinese Sentiment Analysis Models},
  author = {leafiy},
  year   = {2026},
  url    = {https://github.com/leafiy/mia}
}
```
