---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
base_model: convaiinnovations/laya-multilingual
tags:
- sentiment-analysis
- sentiment-classification
- chinese-sentiment-analysis
- text-classification
- chinese
- lightweight
- 情感分析
- 中文情感分析
- 情感分类
- 文本分类
- 舆情分析
- mia
- laya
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
---

# Mia Laya 发布｜322M 中文情感分类模型，单卡每秒 1,977 条

批量做中文情感分类，输入通常只有几十个字，输出只有三个固定选项。为这类任务，我们基于多语言编码器 mmBERT 和 Laya 判别头训练了 Mia Laya，参数量 **322M**，FP32 权重约 **1.3 GB**。

单张 RTX 4090 上，5,372 条短文本推理用时 **2.72 秒**，吞吐为 Mia Decider 2B 的 **5.3 倍**。在 900 条行业模板句上，Laya 答对 843 条，Decider 答对 846 条。

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-laya) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-laya) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-laya) · [Hugging Face 权重](https://huggingface.co/leafiy/mia-laya)

## 一、先说结论

- **短文本分类。** 5,372 条留出文本上，三分类准确率 81.72%。在明确标出正负的文本上只比较这两类概率，二分类准确率 95.4%。
- **行业测试。** 覆盖 30 个行业的 900 条模板句，三分类准确率 93.67%，Macro-F1 93.62%。
- **部署。** 8 GB 显存可运行。Laya 自带批量推理接口，直接返回类别和概率。

## 二、编码器和判别头

底座采用 laya-multilingual，编码器是 22 层 mmBERT-base，隐状态维度 768。我们只训练情感三分类任务，用带类别权重的交叉熵更新编码器和判别头。模型通过一次前向计算给出三类概率，不生成文本。

## 三、怎么用

```bash
pip install laya==0.3.20 huggingface_hub
hf download leafiy/mia-laya --local-dir mia-laya
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-laya --local_dir mia-laya
(cd mia-laya && sha256sum -c final.sha256)
```

```python
import json
from laya import load

agent = load("mia-laya/final", device="cuda")
with open("mia-laya/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

texts = ["这家店的服务真的没话说", "菜不错就是贵", "外卖送到时汤洒了一半"]
rows = [{"text": text} for text in texts]
for text, result in zip(texts, agent.predict_batch(rows, questions, batch_size=64, sort_by_length=True)):
    answer = result["answers"]["sentiment"]
    print(text, answer["choice"], answer["probabilities"])
```

`choice` 返回预测类别，`probabilities` 返回各类概率。批量测速时，我们每次送入 512 条，用 `sort_by_length=True` 将长度相近的输入排在一起，再按每批 64 条做前向计算。

## 四、评测结果

### 一张 RTX 4090 上的批量推理

我们用同一批 5,372 条中文短文本对比三个版本。Laya 用时最短，平均每秒处理 1,977 条。

| 模型 | 5,372 条用时 | 每秒处理条数 |
| --- | ---: | ---: |
| Mia Decider 2B | 14.31 秒 | 375 |
| Mia Qwen3.5 2B | 8.59 秒 | 626 |
| Mia Laya 322M | **2.72 秒** | **1,977** |

### 真实短文本和行业模板句

[留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)有 5,372 条中文短文本。我们按来源批次划分训练集和留出集，用大模型重新标注。留出集中负面 893 条，中性 2,612 条，正面 1,867 条。

另有一套行业测试集，包含 30 个行业、5 种文体的 900 条模板句，三类情感各 300 条。下表最后一列来自行业测试集，其余指标来自留出集。ECE 衡量预测置信度与实际准确率的差距，越小越好。

| 三分类模型 | 准确率 | Macro-F1 | 中性召回率 | ECE | 行业模板句准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mia Decider 2B | **88.12%** | **87.05%** | 87.6% | **0.0102** | 94.00% |
| Mia Qwen3.5 2B | 87.10% | 85.64% | **89.2%** | 0.0159 | **94.11%** |
| Mia Laya 322M | 81.72% | 80.28% | 77.0% | 0.0357 | 93.67% |

在行业模板句上，Mia Laya、Decider 和 Qwen3.5 分别答对 843、846 和 847 条。换成留出集，Laya 与 Decider 的准确率相差 6.40 个百分点。

## 五、训练时如何处理类别不均衡

72,610 条训练数据中，负面 14,525 条，中性 30,858 条，正面 27,227 条。中性样本数是负面的两倍多。我们按类别频数反比给交叉熵加权，三类权重依次为 1.67、0.78 和 0.89。

校准阶段拟合出的温度为 1.9488。校准集上的 ECE 从 0.0871 降到 0.0226，温度随权重保存，由 SDK 自动应用。

[文本归一化脚本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py) · [下载评测集](https://github.com/leafiy/mia/tree/main/data/eval) · [查看完整评测](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 六、怎么选

Laya 适合批量标注和离线统计。它的训练集去掉了 3,502 条褒贬混合的样本。需要把这类评价归入中性，可以用 [Qwen3.5 版](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) 或 [Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b)。还想分别提取正负评价时，再调用 [Mia Evidence](https://github.com/leafiy/mia/tree/main/models/mia-evidence-2b)。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)（revision `e4e9ddf2`），编码器 jhu-clsp/mmBERT-base（22 层，hidden 768，256k 词表）+ Laya 两层判别头 |
| 参数量 | 322M |
| 输入 | Laya 的 `state`（`{"text": ...}`）加 `questions.json` 里的三选一问题 |
| 输出 | `负面 / 中性 / 正面`。温度 1.9488 已写进 `rl_agent_config.json`，`laya.load` 会自动应用 |
| 权重 | `final/model.safetensors`，FP32，约 1.3 GB。另有 `rl_agent_config.json`、`encoder/config.json`、`tokenizer/` |
| 训练 | 3 轮，有效 batch 256，AdamW 编码器 2e-5 / 头 1e-4，类别权重 balanced，RTX 3080 约 25 分钟 |
| 依赖 | `laya==0.3.20`（当时环境 torch 2.14.0、transformers 5.17.0） |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-laya) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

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
