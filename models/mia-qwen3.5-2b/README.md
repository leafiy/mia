---
license: apache-2.0
language:
- zh
pipeline_tag: text-classification
library_name: transformers
base_model: Qwen/Qwen3.5-2B
tags:
- sentiment-analysis
- sentiment-classification
- chinese-sentiment-analysis
- text-classification
- chinese
- qwen3.5
- 情感分析
- 中文情感分析
- 情感分类
- 文本分类
- 舆情分析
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
---

# Mia Qwen3.5 2B 发布｜用 Transformers 做中文情感分类，中性召回率 89.2%

原版 Qwen3.5-2B 按三分类定义直接作答，在 5,372 条中文短文本上准确率为 63.72%。我们保留它的文本主干，接入一个线性分类头，用 76,112 条数据全量微调，**同一批文本上的准确率提高到 87.10%**。

变化最大的是中性。2,612 条中性文本里，原版判对 917 条，微调后判对 **2,329 条**。

[模型与代码](https://github.com/leafiy/mia/tree/main/models/mia-qwen3.5-2b) · [评测记录](https://github.com/leafiy/mia/tree/main/reports/mia-qwen3.5-2b) · [ModelScope 权重](https://modelscope.cn/models/leafiy2/mia-qwen3.5-2b) · [Hugging Face 权重](https://huggingface.co/leafiy/mia-qwen3.5-2b)

## 一、先说结论

- 中性召回率从 35.1% 提高到 **89.2%**。误判为负面的中性文本从 1,268 条减少到 143 条。
- 在覆盖 30 个行业的 900 条模板句上，三分类准确率 **94.11%**，中性召回率 90.3%。
- 运行时只需要 PyTorch 和 Transformers。单张 RTX 4090、batch 64，每秒处理 **626 条**，显存占用约 6.6 GiB。

## 二、模型结构

我们从 Qwen3.5-2B 里取出 24 层文本主干，去掉视觉塔、语言模型输出层和多 token 预测头。分类头的输入是最后一个有效 token 的 2,048 维隐状态，输出三个 logits。

模型目录里保留了训练用的模板和标签顺序。推理时采用右侧填充，不额外添加特殊 token。将 logits 除以温度 1.7063 后做 softmax，即可得到三类概率。

## 三、怎么用

```bash
pip install "torch>=2.14" "transformers>=5.17" huggingface_hub
hf download leafiy/mia-qwen3.5-2b --local-dir mia-qwen3.5-2b
# 下载也可改用 ModelScope，先安装 modelscope，再执行下一行
# modelscope download --model leafiy2/mia-qwen3.5-2b --local_dir mia-qwen3.5-2b
(cd mia-qwen3.5-2b && sha256sum -c final.sha256)
```

```python
import json, torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5TextForSequenceClassification

final = 'mia-qwen3.5-2b/final'
cfg = json.load(open(f'{final}/sentiment-config.json', encoding='utf-8'))
tok = AutoTokenizer.from_pretrained(final)          # 右侧 padding，线性注意力层要求如此
model = Qwen3_5TextForSequenceClassification.from_pretrained(final, dtype=torch.bfloat16).cuda().eval()

texts = ['今天去了趟银行，排了二十分钟', '菜不错就是贵']
enc = tok([cfg['template'].format(text=t) for t in texts], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
with torch.inference_mode():
    probs = (model(**enc).logits.float() / cfg['temperature']).softmax(-1)
for t, p in zip(texts, probs):
    print(t, cfg['labels'][p.argmax().item()], dict(zip(cfg['labels'], [round(x, 3) for x in p.tolist()])))
```

两条示例的输出都是中性。「今天去了趟银行，排了二十分钟」是在记录经过，「菜不错就是贵」则包含方向相反的两种评价。

## 四、评测结果

[留出集](https://github.com/leafiy/mia/blob/main/data/eval/unseen-test.jsonl)有 5,372 条中文短文本。我们按来源批次划分训练集和留出集，用大模型重新标注。留出集中负面 893 条，中性 2,612 条，正面 1,867 条。

### 全量微调前后

原版 Qwen3.5-2B 用同样的三类定义做零样本分类。我们关闭思考模式，在下一个 token 的位置只比较三个候选项。微调版直接读取分类头。两套评测的文本和参考标签保持一致。

| 模型 | 留出集准确率 | Macro-F1 | 中性召回率 | ECE | 900 条行业模板句准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B 零样本 | 63.72% | 62.83% | 35.1% | 0.1343 | 79.44% |
| **Mia Qwen3.5 2B** | **87.10%** | **85.64%** | **89.2%** | **0.0159** | **94.11%** |

### 原来那些中性文本被判成了什么

我们单独统计了 2,612 条参考标签为中性的文本。微调后，多认出了 1,412 条，主要变化是将中性误判为负面的情况减少了 1,125 条。

| 模型 | 判为负面 | 判为中性 | 判为正面 |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B 零样本 | 1,268 | 917 | 427 |
| **Mia Qwen3.5 2B** | 143 | **2,329** | 140 |

同一批中性文本，[Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b) 判对 2,289 条，[Laya](https://github.com/leafiy/mia/tree/main/models/mia-laya) 判对 2,012 条。

## 五、训练数据和概率校准

做三分类时，我们遇到一个标注问题。像「菜不错就是贵」这样一句话，单看前半句和后半句，标注结果正好相反。我们在标注时单独给出「褒贬混合」选项，训练时再合并到中性。这样既保留了没有表态的文本，也保留了 3,502 条包含正负两种评价的文本。

两轮全量微调后，我们用独立的 4,926 条样本拟合单个温度。校准集上的 ECE 从 0.0611 降到 0.0130，最终留出集 ECE 为 0.0159。

[文本归一化脚本](https://github.com/leafiy/mia/blob/main/scripts/prepare-laya-sentiment.py) · [下载评测集](https://github.com/leafiy/mia/tree/main/data/eval) · [查看完整评测](https://github.com/leafiy/mia/blob/main/docs/report.md)

## 六、怎么选

固定做三分类、希望直接用 Transformers 部署，或数据里有大量事实陈述和转述，可以选择这一版。需要自定义候选项和题目定义时，使用 [Mia Decider](https://github.com/leafiy/mia/tree/main/models/mia-decider-2b)。

## 训练与部署参数

| 项目 | 说明 |
| --- | --- |
| 底座 | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文本主干（24 层，hidden 2048，线性注意力 + 每 4 层一层全注意力），去掉视觉塔、`lm_head` 与 MTP 头，接线性分类头 |
| 参数量 | 1,882M |
| 输入模板 | `文本：{text}\n情感倾向：`，右侧 padding，不加特殊 token，取最后一个非 pad token 的隐状态 |
| 输出 | `负面 / 中性 / 正面`（`sentiment-config.json` 的 `labels`）。logits 先除以温度 1.7063 再 softmax |
| 权重 | `final/model.safetensors`，BF16，约 3.6 GB。`final/config.json` 是 `Qwen3_5TextConfig`，`num_labels=3` |
| 训练 | 全量微调 2 轮，有效 batch 256，AdamW 主干 2e-5 / 头 1e-4，6% warmup 余弦，RTX 4090 约 40 分钟 |
| 依赖 | `torch>=2.14`，`transformers>=5.17`（含 `qwen3_5`） |
| 许可 | Apache-2.0 |

[训练记录](https://github.com/leafiy/mia/blob/main/docs/mia-series.md) · [分项评测](https://github.com/leafiy/mia/tree/main/reports/mia-qwen3.5-2b) · [六个中文模型和下载地址](https://github.com/leafiy/mia#六个中文模型和下载地址)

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
