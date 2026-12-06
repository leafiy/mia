# mia-sentiment-en-2b

English sentiment for short texts: is the writer positive, negative or neutral? One forward pass returns calibrated probabilities for the three answers.

This is the English member of Mia. It continues [mia-decider-2b](https://huggingface.co/leafiy/mia-decider-2b), the Chinese Mia sentiment model, for one epoch on 14,767 English rows. On the English validation set accuracy goes from 0.833 to 0.881, and on the original labels of public test sets it gains up to 16 points.

Weights: [Hugging Face](https://huggingface.co/leafiy/mia-sentiment-en-2b) · configs and evaluation files: [GitHub](https://github.com/leafiy/mia-sentiment-en-2b) · the Chinese Mia series: [leafiy/mia](https://github.com/leafiy/mia)

| | |
| --- | --- |
| Base chain | Qwen/Qwen3.5-2B-Base → [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11 → mia-decider-2b → mia-sentiment-en-2b |
| Parameters | 1,882M (`Qwen3_5ForCausalLM`; answers are read from the option-letter logits at the answer slot) |
| Weights | `final/model.safetensors`, bf16, 3.8 GB; `final/decider_config.json` holds the temperatures |
| Question | `questions.json`: one choice question, the same file was used in training |
| Training data | 14,767 English rows (below) plus 2,606 replay rows of decider's general decision data (15%) |
| Training | `python -m decider.train`, 1 epoch, 101 optimizer steps of 32,768 tokens, lr 4e-6, warmup 10, half of the samples with the question first, `none_prob 0`, bf16, seed 0; about 8 minutes on one RTX 4090 |
| Requires | `torch`, `transformers>=5` (with `qwen3_5`), `decider-ai>=1.4` |

The question asks: *Judge the overall attitude the writer expresses in the text.*

- **negative**: the writer criticises, complains, is angry, disappointed, worried or disgusted, or mocks; sarcastic praise counts as negative
- **neutral**: no evaluation by the writer: factual statements, descriptions, reports of good or bad events, questions, instructions, requests; also texts where praise and criticism are both present and neither clearly dominates
- **positive**: the writer praises, approves, is pleased, grateful, hopeful or excited, or recommends

```bash
hf download leafiy/mia-sentiment-en-2b --local-dir mia-sentiment-en-2b
(cd mia-sentiment-en-2b && sha256sum -c final.sha256)
```

## Usage

```python
import json
from decider.infer import Decider

d = Decider('mia-sentiment-en-2b/final')
questions = json.load(open('mia-sentiment-en-2b/questions.json', encoding='utf-8'))
schema = d.schema(questions)
out = schema.batch(['The battery died after two days. Never buying this brand again.'])
out[0]['answers']['sentiment']['probabilities']   # {'negative': 0.9983, 'neutral': 0.0009, 'positive': 0.0007}
```

- The evaluation below cuts texts at 1,000 characters; do the same for long inputs.
- **Large batches of mixed lengths: turn CUDA graphs off.** By default decider captures one CUDA graph per (batch size, length bucket), each holding a prefix cache of the questions. With many different lengths this fills even a 48 GB card. Before `d.schema(...)` set `from decider.schema_engine import SchemaEngine; d._se = SchemaEngine(d.eng, use_graphs=False, chat=d.chat)`; the answers do not change.

## Training data

| Source | Rows | Negative | Neutral | Positive |
| --- | --- | --- | --- | --- |
| real-world English documents (not distributed) | 5,466 | 546 | 3,953 | 967 |
| DynaSent | 2,740 | 584 | 1,436 | 720 |
| TweetEval | 1,642 | 384 | 714 | 544 |
| Amazon Reviews 2023 | 1,341 | 738 | 75 | 528 |
| GoEmotions | 1,185 | 358 | 410 | 417 |
| Tweet Sentiment Extraction | 840 | 271 | 290 | 279 |
| Yelp reviews | 568 | 239 | 46 | 283 |
| SemEval-2018 Task 1 | 188 | 91 | 34 | 63 |
| Movie Rationales | 186 | 109 | 0 | 77 |
| ASTE-V2 | 162 | 49 | 8 | 105 |
| SST-5 | 159 | 61 | 16 | 82 |
| EmoBank | 152 | 16 | 124 | 12 |
| Financial PhraseBank | 138 | 5 | 119 | 14 |

Every text was labelled by an LLM under the criteria above, and kept only where a second opinion agrees:

- real-world documents: labelled again by a second LLM, kept where both agree (5,735 kept, 780 dropped);
- public corpora with a three-way label of their own: kept where the LLM agrees with it (8,609 kept, 2,936 dropped);
- 1,629 public rows without a usable three-way label keep the LLM label.

Overall: 23% negative, 49% neutral, 28% positive. The validation set (1,206 rows) is held out from the same pool under the same rules.

## Evaluation

Both columns are measured on the same rows with the same metrics. mia-decider-2b gets its own Chinese question (answers mapped to English by order), mia-sentiment-en-2b gets the English one.

Validation set, 1,206 rows:

|  | mia-decider-2b | mia-sentiment-en-2b |
| --- | --- | --- |
| Accuracy | 0.833 | 0.881 |
| Macro-F1 | 0.837 | 0.882 |
| Accuracy, public corpora (937 rows) | 0.807 | 0.866 |
| Accuracy, real-world documents (269 rows) | 0.914 | 0.937 |
| Negative precision | 0.975 | 0.915 |
| Neutral recall | 0.951 | 0.867 |
| Positive recall | 0.807 | 0.898 |
| Calibration error (ECE) | 0.068 | 0.028 |

Original labels of the public test splits (human annotation or star ratings mapped to three classes; up to 1,000 rows per source; no test row was used in training):

| Test set | Rows | Accuracy, mia-decider-2b | Accuracy, mia-sentiment-en-2b | Macro-F1, mia-decider-2b | Macro-F1, mia-sentiment-en-2b |
| --- | --- | --- | --- | --- | --- |
| Amazon Reviews 2023 | 1,000 | 0.705 | 0.867 | 0.820 | 0.900 |
| DynaSent | 1,000 | 0.630 | 0.736 | 0.627 | 0.736 |
| Financial PhraseBank | 251 | 0.558 | 0.570 | 0.321 | 0.331 |
| SemEval-2018 Task 1 | 906 | 0.692 | 0.689 | 0.687 | 0.653 |
| SST-5 | 1,000 | 0.711 | 0.807 | 0.663 | 0.699 |
| Tweet Sentiment Extraction | 1,000 | 0.691 | 0.692 | 0.695 | 0.694 |
| TweetEval | 1,000 | 0.727 | 0.712 | 0.702 | 0.696 |
| Yelp reviews | 1,000 | 0.807 | 0.943 | 0.889 | 0.960 |

General decisions are kept: on decider's two English held-out sets mia-sentiment-en-2b scores 0.933 (custom questions) and 0.925 (routing); mia-decider-2b scores 0.935 and 0.927.

## Known limits

- **Financial PhraseBank uses another definition.** Its annotators judge news from an investor's point of view, so "operating profit fell" is negative there and neutral here (a report of a bad event without the writer's own judgement). Accuracy on it is 0.570, with negative recall 0.028.
- **Praise and criticism together count as neutral** unless one side clearly dominates; sarcastic praise counts as negative.
- **Temperatures are inherited** from mia-decider-2b and were not refitted on English; the validation ECE is 0.028.

## License

Apache-2.0, like Qwen3.5 and decider-2b.
