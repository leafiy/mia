# Mia 完整评测

这里是 [README](../README.md) 背后的全部细节：三个发布版和几个未训练基线的成绩、和开源模型的同口径对比、公开数据集上的逐项数字、数据怎么来的和训练配方。六个模型的总结另见 [mia-series.md](mia-series.md)，图表页见 [index.html](index.html)。

## 三个情感版本

| 版本 | 底座 | 参数量 | holdout 5,372 Acc / Macro-F1 | 中文 900 条 Acc / Macro-F1 | 权重 | 加载方式 | 什么时候选它 |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
| `mia-decider-2b` | [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11（在 Qwen3.5-2B-Base 上训练的 Jev 式决策模型）全量微调 | 1,882M | 0.8812 / 0.8705 | 0.9400 / 0.9397 | bf16 约 3.8G，HF / ModelScope 下载 | [decider](https://github.com/Mapika/decider) 的 `Decider`，`schema(...).batch` | 默认推荐。开发集、holdout 和校准误差都是三个里最好的，负面召回 0.851 最高；公开评论集上的正负判断与 `mia-qwen3.5-2b` 持平，微博高 3.3 个百分点。它仍是一个决策模型，同一份权重还能回答你自己写的选择题、是非题和打分题（中文的这部分没有评测，见「局限」）。4090 上每秒约 375 条。 |
| `mia-qwen3.5-2b` | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 文本主干 + 线性分类头 | 1,882M | 0.8710 / 0.8564 | 0.9411 / 0.9411 | bf16 约 3.6G，HF / ModelScope 下载 | `transformers` 的 `Qwen3_5TextForSequenceClassification` | 只要情感三分类、想要更快。中文 900 条最高（比 decider 版多对 1 条），中性召回 0.903 最高；与 Laya 版的差距几乎全在中性文本：客观陈述、转述、褒贬并存的文本它能认出来，负面 / 正面的精确率因此高 8 到 14 个百分点。4090 上每秒约 626 条。 |
| `mia-laya` | [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)（mmBERT-base）判别头微调 | 322M | 0.8172 / 0.8028 | 0.9367 / 0.9362 | fp32 约 1.3G，HF / ModelScope 下载 | `laya` SDK 0.3.20 的 `laya.load` | 吞吐优先。4090 上每秒约 1,977 条，一张 8G 卡就能跑。 |

三个版本都在同一套评测集上评，标签口径相同；数字都是校准温度之后的。速度是在同一张 RTX 4090 上用同一种方法测的（bf16，batch 64，holdout 5,372 条端到端，`reports/*/throughput.json`）。

对照：未微调的原版 Qwen3.5-2B 用同一套三分类口径零样本作答，holdout 0.6372 / 0.6283，中文 900 条 0.7944 / 0.7738。

## 和常见开源中文情感模型对比

| 模型 | 类别 | holdout 5,372 三分类 | 中文 900 条三分类 | holdout 正负二选一 | 900 条正负二选一 | ChnSentiCorp | 网购评论 | eprstmt | 微博 | DMSC Macro-F1 | 4090 每秒条数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [**mia-decider-2b**](https://huggingface.co/leafiy/mia-decider-2b) | 负 / 中 / 正 | **0.881** | 0.940 | **0.978** | **1.000** | 0.880 | 0.921 | 0.893 | **0.830** | **0.519** | 375 |
| [**mia-qwen3.5-2b**](https://huggingface.co/leafiy/mia-qwen3.5-2b) | 负 / 中 / 正 | 0.871 | **0.941** | 0.972 | **1.000** | 0.882 | 0.922 | 0.897 | 0.798 | 0.499 | 626 |
| [**mia-laya**](https://huggingface.co/leafiy/mia-laya) | 负 / 中 / 正 | 0.817 | 0.938 | 0.954 | 0.995 | 0.883 | 0.919 | 0.882 | 0.803 | 0.467 | 1,977 |
| [Erlangshen-Roberta-330M-Sentiment](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment) | 负 / 正 | 0.452 | 0.656 | 0.880 | 0.983 | **0.968** | **0.989** | **0.997** | 0.729 | 0.415 | 1,378 |
| [Erlangshen-Roberta-110M-Sentiment](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment) | 负 / 正 | 0.448 | 0.646 | 0.871 | 0.968 | 0.962 | 0.979 | 0.982 | 0.721 | 0.409 | 3,809 |
| [uer/roberta-base-finetuned-dianping-chinese](https://huggingface.co/uer/roberta-base-finetuned-dianping-chinese) | 负 / 正 | 0.455 | 0.657 | 0.885 | 0.985 | 0.877 | 0.894 | 0.795 | 0.726 | 0.414 | 3,812 |
| [uer/roberta-base-finetuned-jd-binary-chinese](https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese) | 负 / 正 | 0.431 | 0.654 | 0.839 | 0.982 | 0.834 | 0.928 | 0.902 | 0.704 | 0.455 | 3,795 |
| [cardiffnlp/twitter-xlm-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | 负 / 中 / 正 | 0.693 | 0.664 | 0.921 | 0.750 | 0.809 | 0.894 | 0.848 | 0.813 | 0.397 | 3,650 |
| [lxyuan/distilbert-base-multilingual-cased-sentiments-student](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student) | 负 / 中 / 正 | 0.486 | 0.560 | 0.885 | 0.817 | 0.852 | 0.903 | 0.864 | 0.797 | 0.447 | 6,699 |
| [tabularisai/multilingual-sentiment-analysis](https://huggingface.co/tabularisai/multilingual-sentiment-analysis) | 五档合为三类 | 0.622 | 0.777 | 0.837 | 0.785 | 0.822 | 0.868 | 0.841 | 0.668 | 0.374 | 6,556 |

同一套评测、同一台 RTX 4090（batch 64），脚本 `scripts/evaluate-public-benchmarks.py`（开源模型用 `--model-type hf`）与 `scripts/benchmark-throughput.py`，逐模型报告在 `reports/open-models/`。

![和常见开源中文情感模型对比](charts/open-models.svg)

## 成绩总览

三个发布版和三个未训练的基线全部用同一脚本在三套评测集上重评，每格是 准确率 / Macro-F1 / 中性召回。评测集的定义在「数据」一节。

| 模型 | 底座 | 参数量 | 训练标签 | 类别权重 | epochs | 开发集 4,920 | holdout 5,372 | 中文 CSV 900 |
| --- | --- | ---: | --- | --- | ---: | --- | --- | --- |
| `qwen3.5-2b-zero-shot` | Qwen3.5-2B 原版，未微调，零样本受限选择 | 约 2B | 无（零样本，同一三分类口径的提示词） | — | — | 0.6433 / 0.6361 / 0.362 | 0.6372 / 0.6283 / 0.351 | 0.7944 / 0.7738 / 0.390 |
| `kev-4b-zero-shot` | Kev-4B（Qwen3.5-4B-Base + LoRA + 指针头），零样本 | 4.2B | 无（零样本，同一三分类定义作题面） | — | — | 0.8419 / 0.8251 / 0.854 | 0.8429 / 0.8297 / 0.843 | 0.8667 / 0.8609 / 0.600 |
| `clm-v0.1-8b-zero-shot` | Qwen3-8B + CLM-v0.1-8B 参考头，零样本 | 8B + 18.9M | 无（零样本，数据集自带的短题面） | — | — | 0.3437 / 0.1705 / 0.000 | 0.3475 / 0.1719 / 0.000 | 0.3333 / 0.1667 / 0.000 |
| **`mia-laya`** | Laya multilingual (mmBERT-base) | 322M | 大模型重标（褒贬混合剔除） | balanced | 3 | 0.8108 / 0.7974 / 0.778 | 0.8172 / 0.8028 / 0.770 | 0.9367 / 0.9362 / 0.833 |
| **`mia-qwen3.5-2b`** | Qwen3.5-2B 文本主干 | 1,882M | 大模型重标（褒贬混合并入中性） | none | 2 | 0.8689 / 0.8543 / 0.896 | 0.8710 / 0.8564 / 0.892 | 0.9411 / 0.9411 / 0.903 |
| **`mia-decider-2b`** | decider-2b v11（Qwen3.5-2B-Base + 决策训练） | 1,882M | 大模型重标（褒贬混合并入中性）+ 15% 通用决策回放 | none | 1 | 0.8866 / 0.8763 / 0.888 | 0.8812 / 0.8705 / 0.876 | 0.9400 / 0.9397 / 0.840 |

前三行是没有在 Mia 数据上训练过的基线：

- 原版 Qwen3.5-2B 拿到与 Mia 训练口径相同的三类定义（褒贬并存算中性），关闭思考模式，只比较下一个 token 在「负面 / 中性 / 正面」三个词上的 logits，没有微调也没有校准。它在 holdout 上把 2,612 条中性里的 1,268 条判成负面，负面召回 0.985、中性召回 0.351；微调后的 `mia-qwen3.5-2b` 用同一个底座把 holdout 从 0.6372 抬到 0.8710。批量左填充与逐条不填充的结果在 48 条自检上有 1 条 argmax 不同，概率最大差 0.06。
- Kev-4B 是开源的 Jev 式（System One）决策模型：输入一段文本和若干带定义的题目，一次前向给出每题的概率分布。它的训练数据只有英文，题面用的是同一套三类定义（`scripts/evaluate-systemone-sentiment.py` 里的 `QUESTIONS`），概率用权重自带的温度。它比原版 Qwen3.5-2B 零样本高 20 个点，短板是中性：中文 900 条里 300 条中性，Kev 判错 120 条。
- CLM 的参考头（[Contrastive-LM/CLM-v0.1-8B](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B)）不训练直接用，把每条都判成同一类：中文题面全判正面，换成英文题面（只在开发集上试过）又几乎全判负面（0.3059）。图表里不画它。

![准确率](charts/accuracy.svg)
![中性召回](charts/neutral-recall.svg)

每个模型的完整报告（开发集 / holdout / 中文 CSV 的评估，发布版另有 `metrics.json`、`training-config.json`、`throughput.json`）在 `reports/<模型名>/`，汇总在 `reports/summary.json`。

## 公开数据集上的成绩

三个发布版和其余对照模型都没有在下面任何一个数据集上训练过，全部是直接拿来测。这些集子大多只有正负两类，而 Mia 有三类，所以每个二分类集给四个数：**二选一准确率**只比较正、负两类的概率，是和二分类模型对齐的口径；**三选一严格准确率**把判成中性的行都算错；**判为中性的比例**说明模型有多少行没有给出极性；**只看给出极性的行的准确率**说明它一旦表态有多准。豆瓣影评用星级凑出三类，3 星当中性只是近似。文本先做与训练相同的归一化并截到 512 字。

| 公开数据集 | 行数 | 指标 | `mia-decider-2b` | `mia-qwen3.5-2b` | `mia-laya` | `qwen3.5-2b-zero-shot` | `kev-4b-zero-shot` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp) test，酒店 / 书籍 / 电脑评论 | 1,200 | 二选一准确率 | 0.8800 | 0.8817 | 0.8833 | 0.8583 | 0.8908 |
| | | 三选一严格准确率 | 0.6883 | 0.6508 | 0.8225 | 0.8067 | 0.7750 |
| | | 判为中性的比例 | 0.272 | 0.312 | 0.087 | 0.082 | 0.172 |
| | | 只看给出极性的行的准确率 | 0.9451 | 0.9455 | 0.9005 | 0.8784 | 0.9366 |
| [online_shopping_10_cats](https://huggingface.co/datasets/dirtycomputer/online_shopping_10_cats)，十类商品评论，抽样 | 5,000 | 二选一准确率 | 0.9208 | 0.9224 | 0.9186 | 0.8964 | 0.9302 |
| | | 三选一严格准确率 | 0.7968 | 0.7754 | 0.8786 | 0.8562 | 0.8344 |
| | | 判为中性的比例 | 0.176 | 0.199 | 0.058 | 0.062 | 0.133 |
| | | 只看给出极性的行的准确率 | 0.9672 | 0.9676 | 0.9325 | 0.9130 | 0.9628 |
| [eprstmt](https://huggingface.co/datasets/suolyer/eprstmt)（FewCLUE）test，电商评论 | 610 | 二选一准确率 | 0.8934 | 0.8967 | 0.8820 | 0.8426 | 0.8951 |
| | | 三选一严格准确率 | 0.6738 | 0.6721 | 0.8180 | 0.7918 | 0.7410 |
| | | 判为中性的比例 | 0.298 | 0.298 | 0.087 | 0.092 | 0.223 |
| | | 只看给出极性的行的准确率 | 0.9603 | 0.9579 | 0.8959 | 0.8718 | 0.9536 |
| [weibo_senti_100k](https://huggingface.co/datasets/dirtycomputer/weibo_senti_100k)，微博，表情符号推出的标签，抽样 | 5,000 | 二选一准确率 | 0.8302 | 0.7976 | 0.8030 | 0.8046 | 0.8206 |
| | | 三选一严格准确率 | 0.6570 | 0.6162 | 0.6650 | 0.7810 | 0.5896 |
| | | 判为中性的比例 | 0.240 | 0.271 | 0.192 | 0.034 | 0.319 |
| | | 只看给出极性的行的准确率 | 0.8645 | 0.8455 | 0.8228 | 0.8085 | 0.8658 |
| [DMSC](https://huggingface.co/datasets/BerlinWang/DMSC) 豆瓣影评，1-2 星负 / 3 星中 / 4-5 星正，抽样 | 5,000 | 三分类准确率 | 0.5352 | 0.5120 | 0.5422 | 0.5048 | 0.5982 |
| | | 三分类 Macro-F1 | 0.5190 | 0.4992 | 0.4666 | 0.4214 | 0.5605 |
| | | 中性（3 星）召回 | 0.492 | 0.508 | 0.216 | 0.111 | 0.473 |

![公开数据集](charts/public-benchmarks.svg)

怎么读：

- 商品和酒店评论上，三个 Mia 版本的二选一准确率都在 0.88 到 0.92，`mia-decider-2b` 和 `mia-qwen3.5-2b` 一旦表态准确率 0.945 到 0.968。在这些数据集自己的训练集上微调过的模型通常能报到 0.95 上下，跨领域直接测差 3 到 7 个百分点，主要差在长评论：ChnSentiCorp 平均 100 多字、常常一段夸一段骂，而训练文本不超过 100 字。
- `mia-decider-2b` 和 `mia-qwen3.5-2b` 把两成到三成的评论判成中性，严格准确率因此低。这不是它们读不懂，是它们按训练口径把褒贬并存和纯陈述当成了中性，而这些数据集没有中性这个选项。要用它们做二分类，请比较正负两类概率，不要看 argmax。
- 微博集的标签来自表情符号，不是人工判断；各模型的二选一准确率在 0.80 上下到 0.83，`mia-decider-2b` 最高。
- 豆瓣影评的 3 星并不等于中性，所有模型都只有 0.5 到 0.6。Kev-4B 零样本最高（0.5982），`mia-qwen3.5-2b` 与 `mia-decider-2b` 的 3 星召回在 0.5 左右，是 Laya 版的两倍多，说明它们的“中性”确实抓到了不温不火的评价，但 3 星里一半以上其实带明确褒贬。
- 原版 Qwen3.5-2B 零样本在四个评论集上的二选一准确率比微调后低 2 到 5 个百分点（ChnSentiCorp 0.8583 对 0.8817，商品评论 0.8964 对 0.9224，eprstmt 0.8426 对 0.8967），只在标签本身就噪的微博集上打平。

## 各类别与混淆矩阵

三个发布版在 holdout 上的各类别召回：

![各类别召回](charts/per-class-recall-holdout.svg)

| 模型 | 集合 | 负面 P / R / F1 | 中性 P / R / F1 | 正面 P / R / F1 | 混淆矩阵（行=真值 负/中/正） |
| --- | --- | --- | --- | --- | --- |
| `mia-laya` | holdout | 0.675 / 0.794 / 0.729 | 0.866 / 0.770 / 0.815 | 0.836 / 0.894 / 0.864 | [[709, 160, 24], [296, 2012, 304], [46, 152, 1669]] |
| `mia-qwen3.5-2b` | holdout | 0.811 / 0.774 / 0.792 | 0.861 / 0.892 / 0.876 | 0.914 / 0.889 / 0.901 | [[691, 185, 17], [143, 2329, 140], [18, 190, 1659]] |
| `mia-decider-2b` | holdout | 0.790 / 0.851 / 0.819 | 0.893 / 0.876 / 0.884 | 0.913 / 0.903 / 0.908 | [[760, 113, 20], [182, 2289, 141], [20, 162, 1685]] |
| `mia-laya` | 中文 CSV | 0.859 / 0.997 / 0.923 | 0.984 / 0.833 / 0.903 | 0.987 / 0.980 / 0.983 | [[299, 1, 0], [46, 250, 4], [3, 3, 294]] |
| `mia-qwen3.5-2b` | 中文 CSV | 0.912 / 0.997 / 0.952 | 0.919 / 0.903 / 0.911 | 1.000 / 0.923 / 0.960 | [[299, 1, 0], [29, 271, 0], [0, 23, 277]] |
| `mia-decider-2b` | 中文 CSV | 0.862 / 1.000 / 0.926 | 0.977 / 0.840 / 0.903 | 1.000 / 0.980 / 0.990 | [[300, 0, 0], [48, 252, 0], [0, 6, 294]] |

<p align="center"><img src="charts/confusion-mia-decider-2b-holdout.svg" width="32%"/> <img src="charts/confusion-mia-qwen3.5-2b-holdout.svg" width="32%"/> <img src="charts/confusion-mia-laya-holdout.svg" width="32%"/></p>

`mia-decider-2b` 和 `mia-qwen3.5-2b` 在两套集子上错的方向正好相反：前者多抓负面（holdout 负面召回 0.851 对 0.774），代价是把更多中性判成负面（900 条上 48 对 29）；后者把更多正面判成中性（900 条上 23 对 6）。

三个发布版和三个基线在三套评测集上的全部各类别数字、中文 CSV 分表、训练侧的温度与校准误差，见 [index.html](index.html)。

## mia-decider-2b 的训练方式

训练脚本是 decider 自己的 `python -m decider.train`，照它“接着训已有 decider 权重”的 `delta` 配方，改了两处：预热从 150 步缩到 50 步（这一轮只有 466 步）；关掉“以上都不是”选项增强（`--none_prob 0`），这个增强要从别的干净标签任务借选项，而训练集里只有情感一个任务，开着会直接报错。为了不把一个通用决策模型训成单一分类器，训练集里按 15% 混入 decider 仓库自带的通用决策题（`teacher_data/` 中已训练过的领域，13,432 条），和 Mia 的 76,112 条一起打乱。

**两种打分路径。** decider 默认把题目和选项接在文本后面，每条都要连题面一起重算。训练时我们让一半样本把题面放在前面（decider 的 `--schema_first_prob 0.5`），于是推理时可以把题面单独算一次缓存起来，每条只算文本本身。发布版默认走这条路（`decider_config.json` 里 `schema_first: true`）：

| 路径 | 开发集 Acc / Macro-F1 / 中性召回 | holdout | 中文 900 条 | 公开二分类集（ChnSentiCorp / 网购 / eprstmt / 微博） | DMSC | 4090 每秒 |
| --- | --- | --- | --- | --- | ---: | ---: |
| 题面在前、缓存（默认） | 0.8866 / 0.8763 / 0.888 | 0.8812 / 0.8705 / 0.876 | 0.9400 / 0.9397 / 0.840 | 0.8800 / 0.9208 / 0.8934 / 0.8302 | 0.5352 | 375 |
| 题面在后、每条重算 | 0.8831 / 0.8716 / 0.890 | 0.8762 / 0.8652 / 0.874 | 0.9333 / 0.9327 / 0.803 | 0.8867 / 0.9286 / 0.9049 / 0.8250 | 0.5330 | 129 |

缓存路径在 Mia 自己的三套评测上都更好、快将近 3 倍；在长评论为主的三个公开集上低 0.7 到 1.2 个百分点。温度在后一种路径上拟合（0.9989，几乎不用调），两条路径共用。

![速度](charts/throughput.svg)

## 数据

### 文本从哪里来

自有的中文短文本语料，覆盖电商评论、社交媒体、文学片段、学术与行业文本等，共 570,684 行，来自 1,672 个来源批次。清洗规则：NFKC 归一化，去 HTML、URL、@提及、表情与装饰符号，合并重复标点，只保留归一化后 5 到 100 个 Unicode 字符的行；同一文本不同标签的整组删除。切分按来源批次哈希分组，同一批次的文本不跨切分（80% 训练池、10% 校准池、10% 测试池）。每个批次最多取 100 行进入训练，避免单个来源主导分布，最终采样出 92,724 行：训练 77,259、校准 5,000、开发 5,000、holdout 5,465。训练集不随仓库发布，评测集全部公开。

### 重标

用一个大模型（关闭思考模式，JSON 输出，每批 30 条随机混排，temperature 0）把 92,724 行全部重标，早期标签一概不用。标注口径是五选一：

> 正面：表达满意、赞赏、喜爱、愉快、感谢、期待、推荐等正面态度。
> 负面：表达不满、失望、批评、愤怒、担忧、厌恶、贬损等负面态度；反讽、阴阳怪气按作者实际态度判为负面。
> 中性：客观陈述、信息说明、提问、叙述、事实报道，作者态度或情绪不明显；作者只是转述事实、没有表明自己好恶的也算中性。
> 褒贬混合：同一段里既有明确的褒又有明确的贬，整体倾向无法归为一方。
> 无法判断：乱码、纯数字或时间戳、无实际语义、看不懂的文本。

3,091 批一次全部成功，共 329 万 prompt token、39 万 completion token。「无法判断」1,147 行剔除。

「褒贬混合」在不同版本里处理不同，这是本仓库最重要的一个口径选择：

| 数据集 | 褒贬混合 | 训练行数 | 负面 / 中性 / 正面 | 用于 |
| --- | --- | ---: | --- | --- |
| `relabeled` | 剔除 3,502 行 | 72,610 | 14,525 / 30,858 / 27,227 | `mia-laya` |
| `relabeled-mixed-neutral` | 并入中性 | 76,112 | 14,525 / 34,360 / 27,227 | `mia-qwen3.5-2b`、`mia-decider-2b`（另加 13,432 条通用决策回放） |

![标签分布](charts/label-distribution.svg)

### 评测集（公开）

- `data/eval/test.jsonl`（开发集，4,920 行）与 `data/eval/unseen-test.jsonl`（holdout，5,372 行）：与训练集来自不同批次的真实短文本，标签是大模型重标、褒贬混合并入中性。开发集在训练时用来选模型，holdout 只在最后评一次。`data/eval/calibration.jsonl`（4,926 行）用于拟合温度。三个文件都做过个人信息扫描并剔除了命中的行。
- `data/eval/中文情感测试集_01/02/03.csv`：每份 300 条、三类各 100，覆盖 30 个行业和 5 种文体（问卷回访、社区讨论、用户评价、售后对话、服务记录），是独立标注的模板化基准。它的「中性」多为褒贬并存的过程记录，这正是 `relabeled-mixed-neutral` 口径的来源。与训练文本精确重叠为 0。
- `data/eval/relabel-raw.jsonl`：3,091 批重标的原始回答（行 id 与标签，不含文本），可核对每条标签的来历。
- `data/eval/manifest.json`：各切分的行数、SHA-256、标签分布，以及重标的提示词哈希、token 用量、早期标签到新标签的转移矩阵。

所有评测数字都是各模型在这套公开评测集上用仓库内脚本重新算出来的，不是训练时的记录。

## 训练配方

| | `mia-laya` | `mia-qwen3.5-2b` | `mia-decider-2b` |
| --- | --- | --- | --- |
| 底座 | `convaiinnovations/laya-multilingual`，revision `e4e9ddf2`，mmBERT-base 编码器 + Laya 判别头 | `Qwen/Qwen3.5-2B`，只加载文本主干（`Qwen3_5TextForSequenceClassification`），丢掉视觉塔、lm_head 和 MTP 头 | `Mapika/decider-2b` v11，Hub revision `533964da`（Qwen3.5-2B-Base 经 decider 的监督训练、校准强化学习与 LoRA 阶段），整个语言模型全量微调 |
| 输入 | Laya 的「文本 + 问题 + 三个选项」序列，答案取选项标记位 | `文本：{text}\n情感倾向：`，取最后一个 token 的隐状态过线性头 | 一道 Choice 题：「判断文本作者表达的整体情感倾向。」加三个带定义的选项（`models/mia-decider-2b/questions.json`），答案取选项字母的 logits；一半样本题面在文本前、一半在后，选项顺序每条随机打乱 |
| 目标 | 三分类交叉熵，类别权重 balanced（负面 1.67 / 中性 0.78 / 正面 0.89） | 三分类交叉熵，不加权 | 选项字母上的交叉熵，不加权；另混 13,432 条 decider 自带的通用决策题（15%） |
| 优化 | AdamW，编码器 lr 2e-5、头 lr 1e-4，weight decay 0.01，6% warmup + 余弦，梯度裁剪 1.0 | 同左（主干 lr 2e-5、头 lr 1e-4） | decider 的 `decider.train`：AdamW（β 0.9 / 0.95），lr 8e-6，50 步 warmup + 余弦，梯度裁剪 1.0 |
| batch / epochs | 16 × 累积 16 = 256，3 epochs | 16 × 累积 16 = 256，2 epochs | 每步 2 × 16,384 token（约 190 条），466 步，1 epoch |
| 精度 | fp32 权重 + bf16 自动混合精度，梯度检查点 | 同左 | bf16 权重直接训，梯度检查点 |
| 校准 | 训练后在 calibration 切分上拟合单一温度：1.9488 | 同左：1.7063 | 同左：0.9989 |
| 硬件 / 时长 | RTX 3080 20G，约 25 分钟 | RTX 4090 48G，约 40 分钟 | RTX 4090 48G，约 50 分钟 |
| seed | 42 | 42 | 0 |

两个 Qwen 系版本的线性注意力与因果卷积没有装上 `flash-linear-attention` 和 `causal_conv1d`，用的是 transformers 自带的参考实现，只影响速度。

## 训练心得

几条做下来有用的经验。

**1. 复训噪声要先量出来。** 同一配置在另一张卡上重训一次，各项指标差异不超过 0.004。有了这个数，0.02 的提升才敢说是真的。三块钱电费换一个置信区间，很值。

**2. 温度校准一定要做，而且要存进模型配置。** 微调后的分类器普遍过度自信，校准前 ECE 在 0.09 左右，一次一维搜索就能把它压到 0.02 以下。推理时不除温度，置信度就没法用来做「拿不准的交给人」。决策模型是例外：decider 本来就有一个专门校准概率的强化学习阶段，接着训之后拟合出的温度是 0.9989，几乎不用调。

**3. 工程上的坑，记下来省别人一下午。** 有的大模型接口默认开着思考模式，20 个 token 的 `max_tokens` 只够它想不够它答，要在请求里显式关掉；Qwen3.5 多模态检查点的权重里有 `model.visual.*`、`lm_head.*` 和 `mtp.*`，加载文本分类头时要显式跳过；Gated DeltaNet 的参考实现能跑但慢一倍，装不上 Triton 内核也别卡在那里；venv 换过目录之后 `pip` 的 shebang 会指向旧路径，用 `python -m pip`。

**4. 题面越长越慢，能缓存就缓存。** decider 默认每条都把题目和三段定义拼在文本后面，每秒只有 129 条；把题面放前面只算一次，每秒 375 条，holdout 还从 0.8762 升到 0.8812，前提是训练时就让一部分样本用这种排法。

## 多维版：mia-vad-2b

三分类只回答态度偏哪边。`mia-vad-2b` 一次多给五项：效价（−3～+3）、唤醒度（0～4）、支配度（0～4）、主导情绪（喜悦、愤怒、悲伤、恐惧、惊讶、厌恶、无明显情绪七选一）和情绪强度（0～3）。底座同样是 decider-2b v11，整体态度那道题和 `mia-decider-2b` 一字不差，三分类成绩持平：holdout 0.8816（`mia-decider-2b` 0.8812），中文 900 条 0.9367（0.9400），ECE 0.0106。模型卡在 [models/mia-vad-2b/](../models/mia-vad-2b/README.md)，权重同时放在 [ModelScope leafiy2/mia-vad-2b](https://modelscope.cn/models/leafiy2/mia-vad-2b)。

### 成绩

金标 2,000 条由第三个大模型按同一份口径标注：1,454 条随机抽取（下表前五行用其中金标判为可用的 1,439 条），546 条按稀有情绪补抽（Macro-F1 用全部 1,981 条可用的）。对照是未训练的 `mia-decider-2b` 直接回答同样六道题，以及标注者之一 Qwen3.8-27B。27B 的标签进了训练集、稀有部分又是按它的判断挑的，它和金标的一致度偏高，只作参照。

| | `mia-vad-2b` | `mia-decider-2b` 零样本 | Qwen3.8-27B |
| --- | ---: | ---: | ---: |
| 效价 r | 0.881 | 0.845 | **0.908** |
| 唤醒度 r | **0.845** | 0.791 | 0.813 |
| 支配度 r | **0.600** | 0.459 | 0.574 |
| 强度 r | **0.817** | 0.735 | 0.795 |
| 主导情绪准确率 | 0.792 | 0.737 | **0.810** |
| 主导情绪 Macro-F1 | 0.671 | 0.500 | **0.707** |

两份训练和挑选时都没碰过的公开考卷：

| | `mia-vad-2b` | `mia-decider-2b` 零样本 | Qwen3.8-27B |
| --- | ---: | ---: | ---: |
| CVAT 2,931 句，效价 r | 0.843 | **0.857** | 0.740 |
| CVAT，唤醒度 r | **0.549** | 0.522 | 0.486 |
| CVAT 新闻 1,471 句，效价 r | 0.791 | **0.826** | 0.635 |
| SMP2020-EWECT 微博 4,998 条，准确率 | **0.711** | 0.696 | 0.689 |
| SMP2020-EWECT，Macro-F1 | **0.698** | 0.628 | 0.678 |
| SMP2020-EWECT，惊讶 F1 | 0.561 | 0.254 | **0.568** |

CVAT 是人工 1～9 分的效价和唤醒度评分，相关系数用模型各档概率的期望（T=1）算。EWECT 没有厌恶类，判成厌恶的算错，27B 只算它判为可用的 4,920 条。CVAT 上效价比零样本低 0.014，差距几乎都在新闻句：我们的口径把作者没表态的负面报道判为中性效价，CVAT 的评分人按事件本身打分；酒店、汽车、笔记本、书评四类评论都持平或更高。可以用 `scripts/evaluate-mia-vad-external.py` 重算这两份考卷。

### 数据与训练

- **文本**：Mia 原有的 76,112 条三分类数据，加 42,000 条新的中文短文本（社媒、电商、文学、医疗等），不公开。
- **标签**：口径写在 [models/mia-vad-2b/rubric.md](../models/mia-vad-2b/rubric.md)。Qwen3.8-27B 标全部候选；第二个大模型重标随机 20%，以及 27B 判出恐惧、惊讶、厌恶、愤怒、悲伤的行（27B 判的这几类，金标只认同 33%～77%）；第三个大模型标 2,000 条金标，再定向纠正 3,000 条：27B 判出稀有情绪的、两家分歧最大的、和 `mia-decider-2b` 三分类相反的各 1,000 条。主导情绪两家一致才学，不一致的这道题不学。金标随机部分三方的 Krippendorff α：效价 0.889，唤醒度 0.793，强度 0.779，主导情绪 0.699，三分类 0.797，支配度只有 0.528。
- **配方**：decider 自己的 `python -m decider.train`，从 decider-2b v11 原版训 1 轮，lr 8e-6，warmup 180，每步 32,768 token，一半样本题面在前，`none_prob 0`，另混 15% 的 `teacher_data` 回放；RTX 4090 上 1 小时 56 分（`reports/mia-vad-2b/training-config.json`）。

### 几条心得

- **两道选择题要分开定温度。** decider 只按题型给温度，整体态度和主导情绪都是选择题；合在一起拟合出 1.32～1.36，套在三分类上让 ECE 从 0.01 升到 0.043。现在三分类 1.04 写在 `choice`，主导情绪 1.2 另存为 `emotion_temperature`，用时按 p^(1.04/1.2) 换算再归一。
- **评测和推理要用同一种线性注意力实现。** 训练装了 flash-linear-attention，快了约一半；推理时它和 transformers 自带实现的概率平均差 0.0013，中文 900 条会翻 2～3 条。所有评测都用自带实现，和 `mia-decider-2b` 的数字同口径。

## 依据词版：mia-evidence-2b

前面几个模型只给判断，不说依据。`mia-evidence-2b` 接在 `mia-decider-2b` 后面：给一条文本和它的整体态度，从原文里摘出最多 5 个承载态度的词或短语，每个词标出往积极还是消极拉、属于 28 类词语标签里的哪一类；整句再标一个表达模式（12 类，如否定翻转、反讽反转、让步转折）、是否有真正的否定和最关键的触发短语。它是一个小的生成模型，底座 Qwen3.5-2B。模型卡在 [models/mia-evidence-2b/](../models/mia-evidence-2b/README.md)，权重在 [ModelScope leafiy2/mia-evidence-2b](https://modelscope.cn/models/leafiy2/mia-evidence-2b)。

400 条没进训练的文本，以标注模型的结果为准（`reports/mia-evidence-2b/eval.json`）。对照是一个通用的 9B 模型用提示词直接作答，以及标注模型把前 200 条再标一遍：

| | 通用 9B 模型 | `mia-evidence-2b` | 标注模型标第二遍 |
| --- | ---: | ---: | ---: |
| 摘出的词逐字在原文里 | 0.960 | **0.989** | 0.987 |
| 摘词查准 | 0.638 | **0.806** | 0.889 |
| 摘词查全 | **0.828** | 0.795 | 0.815 |
| 词语标签判对 | 0.446 | **0.706** | 0.775 |
| 表达模式判对 | 0.463 | **0.677** | 0.790 |

- **数据**：从 Mia 的训练切分里抽 4,000 条，由一个大模型按统一规则标成 JSON；12 种表达模式各补了一句定义，标注模型自己标两遍的一致率才到 0.79。
- **训练**：低秩适配（r=32，文本主干的 186 个线性层），lr 1e-4，3 轮，RTX 4090 上 219 秒，适配已并回权重（`reports/mia-evidence-2b/training-config.json`，脚本 `scripts/train-mia-evidence.py`）。全量微调的成绩与它打平。
- **整体态度由谁给很要紧**：换成标注模型自己判的态度，表达模式从 0.677 升到 0.784。`mia-decider-2b` 把褒贬并存判中性，标注规则按占上风的一边判，分歧会带到表达模式上。
- **顺带的标记**：依据词里积极和消极两个方向都有，就是两种评价并存。400 条里标注模型认为并存的 30 条，这样推出 21 条，其中 16 条对。

## 关键短语版：mia-keyphrase-2b

这一个做的不是情感。给一段不超过 500 字的中文材料（文章片段，或拼在一起的多条评论），`mia-keyphrase-2b` 摘出最能代表它在讲什么的关键短语，最多 10 个，逐字来自原文，按重要性从高到低排列。做法和依据词版相同：一个大模型当老师，蒸馏进 Qwen3.5-2B。模型卡在 [models/mia-keyphrase-2b/](../models/mia-keyphrase-2b/README.md)，权重在 [ModelScope leafiy2/mia-keyphrase-2b](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b)。

300 段没进训练的材料，其中 288 段有明确主题。把四家摘的短语混在一起打乱，由一个没参与标注的大模型逐个盲评（合格 / 勉强 / 不合格）；它在看到任何输出之前，先自己写了每段的核心短语（`reports/mia-keyphrase-2b/eval.json`）：

| | 合格 | 勉强 | 不合格 | 核心短语被摘到 |
| --- | ---: | ---: | ---: | ---: |
| `mia-keyphrase-2b` | 58.0% | 39.2% | 2.7% | 80.0% |
| 标注用的大模型 | 57.2% | 38.1% | 4.7% | 80.5% |
| StructBERT 关键短语模型（会议转写数据训练） | 17.3% | 32.1% | 50.6% | 47.5% |

- **数据**：4,000 段中文材料，每个来源文件最多取 3 段，训练和测试来自不同文件；由一个大模型按统一规则摘 5 到 10 个逐字出自原文的短语并排序。
- **训练**：低秩适配（r=32），lr 1e-4，batch 8，3 轮，RTX 4090 上 439 秒（`reports/mia-keyphrase-2b/training-config.json`，脚本 `scripts/train-mia-keyphrase.py`）。
- **学生追平了老师**。`mia-keyphrase-2b` 和标注模型的合格率几乎一样。
- **别用逐字对答案来评**。和标注模型逐字相同的只有 52%，可标注模型自己标两遍也只有 65% 到 68%：一段话里成立的关键短语不止 8 个。逐个评短语本身合不合格，才分得清好坏。
- **词没有被切碎**。摘出的短语两端落在分词边界上的占 98%，切在词中间的只占全部短语的 1%。

评测方法的来龙去脉见 [mia-series.md](mia-series.md)。

## 局限

- 开发集和 holdout 的标签来自一个大模型的重标，0.88 是与它的一致率。同一个模型既标训练集又标评测集，它自身的系统性偏好测不出来。中文 900 条和五个公开数据集是独立的印证，但前者是模板生成的，后者没有中性类。
- 「褒贬混合」在 `mia-qwen3.5-2b` 和 `mia-decider-2b` 里被当作中性来学，这是业务口径的选择。如果你的场景需要把“既夸又骂”单独挑出来，它们做不到；在没有中性类的数据上用它们，请比较正负两类的概率。
- `mia-decider-2b` 的通用判断只在 decider 自带的英文留出领域上核对过。它能回答中文的自定义题目（比如「这条需要当天处理吗」），但我们没有中文评测集，不要把这部分当成有准确率保证的功能。它也只在带 CUDA graphs 的路径上快；CPU 或 Apple 芯片上走逐条重算的路径，慢得多。
- 训练文本只有 5 到 100 个字符，清洗时去掉了表情符号；长文、多段评论、表情包为主的文本不在训练分布里，公开数据集上的长评论已经能看到影响。
- 三个版本的负面召回在 0.77 到 0.85，是三类里最低的；剩余错误集中在负面与中性之间，多是不带评价词的负面事实陈述。
- 词典标签对应的文本仍在训练池里（只是它们的早期标签没有被使用），来源家族字段在导出时丢失，无法单独剔除。

## 复现评测

```bash
# Laya 版：holdout 与中文 900 条
python scripts/test-laya-sentiment.py --device cuda:0 --batch-size 64
python scripts/evaluate-laya-chinese-csv.py --device cuda:0 --batch-size 64

# Qwen 版
python scripts/evaluate-qwen-sentiment.py --model models/mia-qwen3.5-2b/final --data data/eval/unseen-test.jsonl
python scripts/evaluate-qwen-sentiment.py --model models/mia-qwen3.5-2b/final --csv

# decider 版（PYTHONPATH 指向 decider 仓库）；去掉 --schema-cache 就是题面在后的路径
python scripts/evaluate-systemone-sentiment.py --impl decider --model models/mia-decider-2b/final --schema-cache --data data/eval/unseen-test.jsonl
python scripts/evaluate-systemone-sentiment.py --impl decider --model models/mia-decider-2b/final --schema-cache --csv

# 五个公开数据集（从 Hugging Face Hub 下载到 data/public-cache/，约 170M）
python scripts/evaluate-public-benchmarks.py --model-type qwen --model models/mia-qwen3.5-2b/final
python scripts/evaluate-public-benchmarks.py --model-type laya --model models/mia-laya/final
python scripts/evaluate-public-benchmarks.py --model-type decider --model models/mia-decider-2b/final --schema-cache

# 速度（holdout 5,372 条端到端）
python scripts/benchmark-throughput.py --model-type qwen --model models/mia-qwen3.5-2b/final
python scripts/benchmark-throughput.py --model-type laya --model models/mia-laya/final
python scripts/evaluate-systemone-sentiment.py --impl decider --model models/mia-decider-2b/final --schema-cache --throughput

# 零样本对照：原版 Qwen3.5-2B、Kev-4B（Kev 在它自己的 uv 环境里跑）
python scripts/evaluate-qwen-zero-shot.py --model-dir /path/to/Qwen3.5-2B --data data/eval/unseen-test.jsonl
python scripts/evaluate-systemone-sentiment.py --impl kev --model jaredpalmer/kev-4b --data data/eval/unseen-test.jsonl
```

训练脚本（`train-laya-sentiment.py`、`train-qwen-sentiment.py`，以及 decider 版的数据构建 `prepare-decider-sentiment.py` + decider 仓库的 `python -m decider.train`，完整参数在 `reports/mia-decider-2b/training-config.json`）、重标脚本（`relabel-laya-dataset.py`，任何 OpenAI 兼容的对话接口都能用）和数据构建脚本（`prepare-laya-sentiment.py`）都在 `scripts/`。没有训练集它们跑不起来，放出来是为了把每一步怎么做的说清楚。

`mia-vad-2b` 的两份外部考卷可以这样重算（数据自行下载：CVAT 在 [NYCU-NLP/Chinese-EmoBank](https://github.com/NYCU-NLP/Chinese-EmoBank)，EWECT 是 SMP2020 微博情绪分类评测通用微博的 `usual_test_labeled.txt`）：

```bash
python scripts/evaluate-mia-vad-external.py --model models/mia-vad-2b --cvat CVAT_all_SD.csv --ewect usual_test_labeled.txt \
    --output reports/mia-vad-2b/external-rerun.json
```

它的训练集和金标不公开，`reports/mia-vad-2b/eval.json` 里的验收评测在仓库里重跑不了。

## 目录

```
models/mia-decider-2b/           模型卡、mia.json、final.sha256、questions.json（训练与推理用的题目）；final/（bf16 权重、tokenizer、decider_config.json）从 HF / ModelScope 下载
models/mia-qwen3.5-2b/           模型卡、mia.json、final.sha256；final/（bf16 权重、tokenizer、sentiment-config.json）从 HF / ModelScope 下载
models/mia-laya/                 模型卡、mia.json、final.sha256、questions.json（推理时的问题定义）；final/（fp32 权重、encoder 配置、tokenizer）从 HF / ModelScope 下载
models/mia-vad-2b/               模型卡、mia.json、final.sha256、questions.json（六道题）、rubric.md（标注口径）；final/（bf16 权重、tokenizer、decider_config.json）从 ModelScope 下载
models/mia-evidence-2b/          模型卡、mia.json、final.sha256、evidence-config.json（输入模板与标签表）；final/（bf16 权重、tokenizer）从 ModelScope 下载
models/mia-keyphrase-2b/         模型卡、mia.json、final.sha256、keyphrase-config.json（输入模板）；final/（bf16 权重、tokenizer）从 ModelScope 下载
data/eval/                       开发集、holdout、校准集、三份中文 CSV、重标原始回答、manifest
reports/<模型名>/                 三个发布版和几个零样本基线的开发集 / holdout / 中文 CSV 报告，发布版另有训练配置与速度
reports/public/                  各模型在五个公开数据集上的报告
reports/open-models/             Mia 三个版本与 7 个常见开源中文情感模型的同口径对比
reports/summary.json             全部成绩的汇总，docs 由它生成
docs/index.html, docs/charts/    图表页与 SVG（docs/build_docs.py 生成）
docs/report.md                   完整评测（本文）
docs/mia-series.md               六个模型的总结：各自做什么、怎么训练
scripts/                         数据构建、重标、训练、评估、测速脚本
```
