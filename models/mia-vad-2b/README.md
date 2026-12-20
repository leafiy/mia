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

# Mia VAD 2B · 同样是负面，分清愤怒和悲伤

「太气人了」和「心里空落落的」都能归到负面。前一句更像愤怒，后一句更像悲伤。

想知道是哪种情绪、强度有多大、作者觉得自己能不能掌控局面，**只需一份约 3.8 GB 的权重**。Mia VAD 把情感三分类和五道情绪题放在一起，一次调用就能拿到六组概率。

| 输出 | 含义 |
| --- | --- |
| 整体态度 | 负面、中性、正面 |
| 效价 | 从不愉快到愉快，0 到 6 分，3 分居中 |
| 唤醒度 | 从平静到激动，0 到 4 分 |
| 支配度 | 对局面的掌控感，0 到 4 分 |
| 主导情绪 | 喜悦、愤怒、悲伤、恐惧、惊讶、厌恶、无明显情绪 |
| 情绪强度 | 0 到 3 分 |

## 加了五道情绪题，三分类仍有 88.16%

在同一批 5,372 条留出文本上，Mia Decider 的三分类准确率为 88.12%，Mia VAD 为 **88.16%**，相差 0.04 个百分点。

在 CVAT 的 2,931 句中文上，Mia VAD 预测的效价与人工评分的相关系数为 **0.843**。换到 SMP2020-EWECT 的 4,998 条微博，主导情绪分类准确率为 **71.1%**。

[Mia 项目主页](https://github.com/leafiy/mia) · [ModelScope 下载](https://modelscope.cn/models/leafiy2/mia-vad-2b) · [Hugging Face 介绍](https://huggingface.co/leafiy/mia-vad-2b) · [训练与评测](https://github.com/leafiy/mia/tree/main/reports/mia-vad-2b)

Chinese emotion recognition with sentiment, valence, arousal, dominance, dominant emotion and intensity scores.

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

d = Decider('mia-vad-2b/final')
d._se = SchemaEngine(d.eng, use_graphs=False, chat=d.chat)   # 六道题各带一份题面缓存，按（批大小, 长度）抓 CUDA 图会占满显存
questions = json.load(open('mia-vad-2b/questions.json', encoding='utf-8'))
answers = d.schema(questions).batch(['这家店的服务真的没话说'])[0]['answers']

w = {k: p ** (1.04 / 1.2) for k, p in answers['emotion']['probabilities'].items()}   # 主导情绪换到它自己的温度 1.2
emotion = {k: v / sum(w.values()) for k, v in w.items()}
valence = sum(int(k) * p for k, p in answers['valence']['probabilities'].items()) - 3   # 各档概率的期望，−3～+3
print(answers['sentiment']['probabilities'], max(emotion, key=emotion.get), round(valence, 2))
```

- **打分题取期望。** 用各档概率的期望当分数，上面的相关系数都这样算。唤醒度、支配度、强度的取法和效价一样，只是不减 3。
- **主导情绪要再换一次温度。** decider 的温度只按题型分，三分类和主导情绪都是选择题，配置里的 choice 温度是三分类的 1.04。主导情绪的概率请按 p^(1.04/1.2) 换算再归一，`decider_config.json` 的 `emotion_temperature` 记着 1.2。
- **先归一化。** 输入先做和训练时一样的归一化（[`normalize_text`](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py)），再截到 512 字。
- **CUDA 图要看显存。** 去掉 `d._se = ...` 那一行就走默认的 CUDA 图，结果不变。它按（批大小，长度档）各抓一张图，每张都带一份六道题的前缀缓存，长短不一的文本一多，48G 显卡也会占满。

## 两套公开情绪评测

| 指标 | `mia-vad-2b` | `mia-decider-2b` 零样本 |
| --- | ---: | ---: |
| CVAT 2,931 句，效价 r | 0.843 | **0.857** |
| CVAT，唤醒度 r | **0.549** | 0.522 |
| CVAT 新闻 1,471 句，效价 r | 0.791 | **0.826** |
| SMP2020-EWECT 微博 4,998 条，准确率 | **0.711** | 0.696 |
| SMP2020-EWECT，Macro-F1 | **0.698** | 0.628 |
| SMP2020-EWECT，惊讶 F1 | 0.561 | 0.254 |

CVAT 用 1 到 9 分记录人工评分。表里的相关系数 r 用各档概率的期望计算，温度为 1。SMP2020-EWECT 没有厌恶类，预测为厌恶计错。这两套题均未参与训练和模型选择。

## 六道题分项评测

独立大模型按[同一份标注规范](https://github.com/leafiy/mia/blob/main/models/mia-vad-2b/rubric.md)给 2,000 条文本打分。随机抽取的 1,454 条中有 1,439 条可用，作为前五项的参考。再加入为稀有情绪补抽的样本，主导情绪 Macro-F1 共计 1,981 条。

| 指标 | `mia-vad-2b` | `mia-decider-2b` 零样本 |
| --- | ---: | ---: |
| 效价 r | 0.881 | 0.845 |
| 唤醒度 r | **0.845** | 0.791 |
| 支配度 r | **0.600** | 0.459 |
| 强度 r | **0.817** | 0.735 |
| 主导情绪准确率 | 0.792 | 0.737 |
| 主导情绪 Macro-F1 | 0.671 | 0.500 |

| 三分类评测集 | 成绩 |
| --- | --- |
| 留出测试 5,372 条 | 准确率 0.8816 · Macro-F1 0.8702 · ECE 0.0106（mia-decider-2b：0.8812 / 0.8705 / 0.0102） |
| 开发集 4,920 条 | 准确率 0.8890 · ECE 0.0086 |
| 30 行业 900 条 | 准确率 0.9367（mia-decider-2b：0.9400） |

主导情绪各类 F1 分别为喜悦 0.85、无明显情绪 0.77、悲伤 0.73、恐惧 0.65、厌恶 0.57、愤怒 0.57、惊讶 0.56。

**即将开源** · 情感分类候选版 Mia Pro 在 149 条日常难句上答对 97 条。Mia J28H 在「阴阳怪气」专项里答对 141/150 条。 [看两款模型的实测例句](https://github.com/leafiy/mia)

## 使用建议

- **惊讶找得最不全。** 内部参考标注上查全只有 0.44，多被判成无明显情绪或喜悦。恐惧的查全 0.56，厌恶 0.54。
- **支配度最弱。** 和内部参考标注的相关只有 0.60，几个大模型标注者之间也只有 0.54～0.58，这一项本身就难判。
- **客观报道的负面新闻，效价判中性。** CVAT 的评分人按事件本身打分，所以新闻句上效价相关是 0.79，评论类文本是 0.78～0.94。
- **好评差评并存时，三分类判中性。** 这和 mia-decider-2b 一致。效价和主导情绪按占上风的一边给。

## 底座和训练配方

| 项目 | 说明 |
| --- | --- |
| 底座 | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（Hub revision `533964da`），Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段 |
| 参数量 | 1,882M |
| 题目 | `questions.json`：六道题，`sentiment`、`emotion` 是选择题，`valence`、`arousal`、`dominance`、`intensity` 是打分题。训练和推理用的是同一份 |
| 温度 | 三分类 1.04，打分题 0.88，主导情绪 1.2 |
| 权重 | `final/model.safetensors`，bf16，约 3.8G。`final/decider_config.json` 存温度和训练记录 |
| 训练数据 | Mia 的 76,112 条三分类数据。42,000 条带六项标签的新中文短文本（社媒、电商、文学、医疗等），稀有情绪重复后 48,578 条。decider 自带的通用决策题 22,004 条（15%） |
| 新文本的标签 | 三个大模型按同一份口径标注、复核和定向纠正。主导情绪两家一致才学，三分类只学与 mia-decider-2b 一致的 |
| 训练 | decider 的 `python -m decider.train`，1 轮 1,569 步，每步 32,768 token，lr 8e-6，warmup 180，RTX 4090 约 2 小时 |
| 通用判断 | decider 的两组英文留出题：自定义题 0.932、路由题 0.932（mia-decider-2b 0.935 / 0.927） |
| 速度 | RTX 4090，bf16，batch 32，CUDA 图：67 条/秒（每道题一行，六道题算六行） |
| 依赖 | `torch`，`transformers>=5`（含 `qwen3_5`），`decider-ai>=1.4`（训练与评测用 1.5.0） |
| 许可 | Apache-2.0 |

完整报告在 [GitHub](https://github.com/leafiy/mia) 的 `reports/mia-vad-2b/`（`eval.json` 验收评测，`analysis.json` 校准、分类别与外部评测，`training-config.json` 训练参数与数据构成）。两份外部评测可以用 `scripts/evaluate-mia-vad-external.py` 重算，数据需自行从原发布处下载。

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
