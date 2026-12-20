# Mia 中文情感分析｜把好评和投诉从同一句话里摘出来

> 房间很干净，就是隔音太差，一晚上没睡好

做酒店口碑分析，我想把这条评论用两次。统计客房卫生，它是一条好评。排查隔音问题，它是一条投诉。

用 **Mia Decider** 给整句分类，结果是「中性」。再用 **Mia Evidence** 摘原话，好评和投诉就分开了。

| 好评原话 | 投诉原话 |
| --- | --- |
| 很干净 | 隔音太差、没睡好 |

只统计正面、中性和负面，下载一个 2B 模型就够了。单张 RTX 4090 上，**Mia Decider 用 14.31 秒判完 5,372 条中文短文本，准确率 88.12%**。

[下载 Decider](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [下载 Evidence](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [跑一遍这条评论](#跑一遍开头的酒店评论) · [全部六款模型](#六个中文模型和下载地址) · [English](#english)

**开源预告**　[150 道「阴阳怪气」的题，Mia J28H 答对了 141 道。Mia Pro 也即将开源。](#即将开源的-mia-j28h-和-mia-pro)

## 删了 3,502 条，又把它们加了回来

为了训练 Mia，我们从 57 万多条中文短文本里选出 92,724 条，重新做了情感标注。其中，训练集里有 3,502 条被标成「褒贬混合」。最早训练轻量版时，我们把它们全去掉了。

后来觉得可惜。比如游客写的这句「风景是真的好，但景区管理太差了，排队排了两个小时。」只记一笔差评，风景白夸了。记成好评，排队两小时的事就没了。

训练 Decider 和 Qwen3.5 两款 2B 分类模型时，我们把这 3,502 条都加了回来。褒贬并存、难分主次的句子归到中性。至于每句话里究竟夸了谁、批评了什么，另外训练了一个模型来提取。

下面三句，Decider 都判了中性。后两列是 Evidence 摘出的原话。

| 原文 | 夸在哪儿 | 不满在哪儿 |
| --- | --- | --- |
| 房间很干净，就是隔音太差，一晚上没睡好 | 很干净 | 隔音太差、没睡好 |
| 古镇很有味道，可惜商业化太严重了 | 很有味道 | 商业化太严重 |
| 风景是真的好，但景区管理太差了，排队排了两个小时。 | 风景是真的好 | 管理太差了、排队排了两个小时 |

## 从 400 条评论里找出有褒有贬的那一批

要找有褒有贬的评论，可以筛出同时有积极、消极片段的句子。下面的 `evidence` 就是模型返回的依据词列表。

```python
mixed = {"积极", "消极"} <= {item["contribution"] for item in evidence}
```

400 条短文本里，参考答案标出了 30 条褒贬并存的评论。我们按同一个条件筛选两款模型的结果。

| 模型 | 需要读几条 | 其中几条确实褒贬并存 |
| --- | ---: | ---: |
| [Mia Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | **21** | 16 |
| [Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) | 117 | 17 |

两份名单的命中数只差 1 条。用 Mia，**复核名单从 117 条缩短到 21 条**。

## 做关键词提取，我想把「资金分摊」四个字留在一起

> 老旧小区改造中加装电梯的资金分摊一直是难点

看到「电梯」，还得翻回原文才知道难在谁出钱。用 [Mia Keyphrase 2B](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) 提取，可以把原话里的三个概念都留下来。

```json
{"keyphrases":["老旧小区改造","加装电梯","资金分摊"]}
```

把 298 段材料的参考答案各取前三个短语，一共 894 个。每段最多提取 10 个短语，**Mia 命中 562 个，Chinese Decision Unified 0.8B 命中 278 个**。

把情感证据和关键短语放在一起看。下表按全部参考片段和短语计分，两项都在同一张 RTX 3080 上完成。

| 任务 | Mia 2B 逐字 F1 | Chinese Decision Unified 0.8B 逐字 F1 |
| --- | ---: | ---: |
| [情感证据 · 400 条短文本](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | **58.46%** | 24.35% |
| [关键短语 · 298 段有参考答案的材料](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | **52.46%** | 23.05% |

<details>
<summary>RTX 3080 实测用的样本、输入和计分方式</summary>

Mia 按 Luna 的标注规范做过专项微调。[Chinese Decision Unified 0.8B](https://modelscope.cn/models/quincyqiang/chinese-decision-unified-0.8b) 使用发布权重和[官方跨度头](https://github.com/yanqiangmiffy/chinese-decision/tree/4708ede2c40e31fb8a851d58413c0e24e75f6326)，每项另用 200 条开发样本选择设置。在每条文本内去重，短语逐字相同算命中，再汇总计算微平均 F1。

Evidence 最多提取 5 个片段，输入里有 Decider 预先算好的整句态度。Keyphrase 处理了 300 段材料，计分时取有参考答案的 298 段，共 2,453 个参考短语。

[情感证据对照明细](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) · [关键短语对照明细](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b)

</details>

## 同样是投诉，有人还想争取，有人已经放弃了

「我要投诉到底」和「算了，反正也没人管」都在表达不满。如果要回访，我尤其想知道第二个人觉得自己还有多大把握能改变结果。

心理学里有个量叫支配度，衡量一个人觉得自己多大程度上能掌控局面。满分 4 分，用 [Mia VAD 2B](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) 测这两句，前一句 **3.5 分**，后一句 **1.2 分**。要比较说话的人有多激动，可以看同一次调用返回的唤醒度。

## 即将开源的 Mia J28H 和 Mia Pro

酒店隔音差，有人直接说「一晚上没睡好」。也有人一个「差」字都不写。

| 给 J28H 的原话 | 判断 |
| --- | --- |
| 这隔音效果绝了，楼上小孩背的课文我都会了。 | 负面 |
| 这家民宿差评，住了三天完全不想退房。 | 正面 |
| 这客服效率真高，三天回了我一个“亲”。 | 负面 |
| 这个游戏没救了，我已经连续玩了四十个小时。 | 正面 |

四句都对了。我们一共出了 150 道「阴阳怪气」的题，**Mia J28H 答对 141 道，准确率 94.0%**。现在给 Mia 当老师的是 Opus 和 Astra。拿这类中文反话试下来，J28H 跟两位老师也能打得有来有回。

**Mia J28H** 保留了 28 层，主干约 119 亿参数，又加练了 10,893 条难句。我们从小红书标题、正文、评论和微博中各选 30 条做盲评。120 条里它答对了 95 条，其中 58 条正面全对。

**Mia Pro 还是 2B，日常难句却比现版多答对了 71 条。**149 条日常难句，现版 Decider 答对 26 条，Pro 答对 **97 条**。

我们用 97,887 条软标签重训了 Decider，又把人工复核时总结的 8 条规则写进题目。比如，没抢到票，在句尾加了个「哈哈」，发帖人很可能还在抱怨。

上面是 `mia-j28h` 和 `mia-pro` 两款候选版的成绩。两款模型的正式版即将开源。

## 六个中文模型和下载地址

六款模型都可以单独下载、本地运行，权重采用 [Apache-2.0](#许可) 许可。VAD 和 Keyphrase 的权重从魔搭下载。

| 我想做什么 | 模型和代码 | 实测与输出 | 权重和模型卡 |
| --- | --- | --- | --- |
| 给一批中文短文本标出正面、中性和负面 | [Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 三分类准确率 88.12% | [魔搭](https://modelscope.cn/models/leafiy2/mia-decider-2b) · [HF](https://huggingface.co/leafiy/mia-decider-2b) |
| 从同一条评论里摘出好评和投诉 | [Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b) | 每句最多 5 个片段 | [魔搭](https://modelscope.cn/models/leafiy2/mia-evidence-2b) · [HF](https://huggingface.co/leafiy/mia-evidence-2b) |
| 从文章或评论里摘出完整的主题短语 | [Keyphrase 2B](https://github.com/leafiy/mia/tree/main/models/mia-keyphrase-2b) | 每段最多 10 个短语 | [魔搭](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b) · [HF 介绍](https://huggingface.co/leafiy/mia-keyphrase-2b) |
| 比较情绪的种类、强度和掌控感 | [VAD 2B](https://github.com/leafiy/mia/tree/main/models/mia-vad-2b) | 六项结果一次返回 | [魔搭](https://modelscope.cn/models/leafiy2/mia-vad-2b) · [HF 介绍](https://huggingface.co/leafiy/mia-vad-2b) |
| 在 Transformers 里直接调用分类器 | [Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 中性召回率 89.2% | [魔搭](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) · [HF](https://huggingface.co/leafiy/mia-qwen3.5-2b) |
| 在单张显卡上批量处理短评 | [Laya 322M](https://github.com/leafiy/mia/tree/main/models/mia-laya) | 每秒 1,977 条 | [魔搭](https://modelscope.cn/models/leafiy2/mia-laya) · [HF](https://huggingface.co/leafiy/mia-laya) |

### 同一批短文本，三款分类模型分别要多久

| 三分类模型 | 5,372 条用时 | 每秒条数 | 三分类准确率 | 中性召回率 |
| --- | ---: | ---: | ---: | ---: |
| [Mia Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) | 14.31 秒 | 375 | **88.12%** | 87.6% |
| [Mia Qwen3.5 2B](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) | 8.59 秒 | 626 | 87.10% | **89.2%** |
| [Mia Laya 322M](https://github.com/leafiy/mia/tree/main/models/mia-laya) | **2.72 秒** | **1,977** | 81.72% | 77.0% |

单张 RTX 4090，每批 64 条。[5,372 条留出文本](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)来自与训练集不同的来源批次，标签经过大模型重标。[完整评测和其他开源模型对照](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 跑一遍开头的酒店评论

先下载 [Decider 2B](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b)。下面用魔搭，Hugging Face 用户也可以用 `hf download leafiy/mia-decider-2b --local-dir mia-decider-2b` 下载到同一个目录。

```bash
pip install "torch>=2.14" "transformers>=5.17" "decider-ai>=1.4" modelscope
modelscope download --model leafiy2/mia-decider-2b --local_dir mia-decider-2b
(cd mia-decider-2b && sha256sum -c final.sha256)
```

```python
import json
from decider.infer import Decider

model = Decider("mia-decider-2b/final")
with open("mia-decider-2b/questions.json", encoding="utf-8") as f:
    questions = json.load(f)
schema = model.schema(questions)

texts = ["房间很干净，就是隔音太差，一晚上没睡好", "这家店的服务真的没话说"]
results = schema.batch(texts)
for text, result in zip(texts, results):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])
```

第一句是中性，第二句是正面。只统计评论的整体态度，到这一步就有了三类概率。要看第一句里具体夸了什么、抱怨什么，接着用 [Evidence 2B](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)。

<details>
<summary>接着提取好评和投诉的原话</summary>

沿用上一步的 `texts` 和 `results`，把整句态度转换成 Evidence 的输入标签。

```bash
modelscope download --model leafiy2/mia-evidence-2b --local_dir mia-evidence-2b
(cd mia-evidence-2b && sha256sum -c final.sha256)
```

```python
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

看输出中的 `evidence` 数组。`word` 是原文片段，`contribution` 标出这个片段在句中表达的态度。

</details>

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

Mia offers six Chinese models for sentiment classification, emotion scoring, evidence extraction and keyphrase extraction. [Mia Decider 2B](models/mia-decider-2b/README.md) reaches 88.12% three-way accuracy on 5,372 held-out texts. [Mia Laya](models/mia-laya/README.md) processes 1,977 short texts per second on a single RTX 4090.

[Download the Chinese models](#六个中文模型和下载地址) · [English models](#英文模型) · [Quick start](#跑一遍开头的酒店评论) · [Evaluation data](data/eval/)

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
- 底座：`mia-decider-2b` 和 `mia-vad-2b` 基于 [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b)（Apache-2.0，独立项目，与 TypeSafe AI 无关，底座 Qwen3.5-2B-Base），训练时混入的回放题来自 decider 仓库的 `teacher_data/`（同一许可）。`mia-qwen3.5-2b`、`mia-evidence-2b`、`mia-keyphrase-2b` 基于 Qwen3.5-2B（Apache-2.0）。`mia-laya` 基于 convaiinnovations/laya-multilingual（Apache-2.0），编码器为 jhu-clsp/mmBERT-base。Kev 与 CLM（均为 Apache-2.0）只用于对照，没有进入任何发布权重。
- `mia-punctuation-en-140m` 基于 [Horizon-Labs/punctuation-restoration-small](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)（Apache-2.0，编码器为 jhu-clsp/mmBERT-small，MIT），两者的声明见模型目录下的 `NOTICE`。训练文本来自英文维基百科（CC BY-SA 4.0）、FineWeb 与 FineWeb-Edu（ODC-By 1.0）。
- `mia-vad-2b` 评测用的 CVAT 与 SMP2020-EWECT 不在本仓库里，请按各自发布方的条款下载使用。
- `mia-punctuation-en-140m` 评测用的 BEA-2019 W&I+LOCNESS 不在本仓库里，请按发布方的条款下载使用。
- 四个英文版各从对应的中文模型接着训，底座同中文版：`mia-sentiment-en-2b`、`mia-vad-en-2b` 经 decider-2b，`mia-evidence-en-2b`、`mia-keyphrase-en-2b` 经 Qwen3.5-2B。训练和评测用到的公开语料（见各模型卡）不在本仓库里，请按各自发布方的条款下载使用。
- 本仓库的代码、报告与评测数据的许可待定。

## 致谢

Laya（convaiinnovations）、Horizon Labs、Qwen 团队、jhu-clsp 的 mmBERT、decider（Mapika）、Kev（jaredpalmer）、CLM（Contrastive-LM），以及 ChnSentiCorp、online_shopping_10_cats、eprstmt、weibo_senti_100k、DMSC、CVAT（Chinese EmoBank）、SMP2020-EWECT、BEA-2019 W&I+LOCNESS、Wikipedia、FineWeb，以及英文版用到的 DynaSent、TweetEval、Amazon Reviews 2023、GoEmotions、Tweet Sentiment Extraction、Yelp reviews、SemEval-2018 Task 1、Movie Rationales、ASTE-V2、SST-5、EmoBank、Financial PhraseBank、OpenKP、KP20k、KPTimes、Inspec、SemEval-2017 Task 10 这几个公开数据集的整理者。
