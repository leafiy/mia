# mia-vad-en-2b

Six judgements on an English short text in one pass, each as calibrated probabilities:

- sentiment: negative / neutral / positive, the same question as [mia-sentiment-en-2b](https://huggingface.co/leafiy/mia-sentiment-en-2b)
- valence 0–6 (3 = no leaning)
- arousal 0–4
- dominance 0–4
- dominant emotion: joy, anger, sadness, fear, surprise, disgust, none
- emotion intensity 0–3

This is the English version of [mia-vad-2b](https://modelscope.cn/models/leafiy2/mia-vad-2b), Mia's multi-dimensional emotion model. It continues mia-vad-2b for one epoch on English data. Against human ratings it correlates at r 0.855 on SemEval-2018 valence and 0.710 on EmoBank valence.

Weights: [Hugging Face](https://huggingface.co/leafiy/mia-vad-en-2b) · configs and evaluation files: [GitHub](https://github.com/leafiy/mia-vad-en-2b) · the Chinese Mia series: [leafiy/mia](https://github.com/leafiy/mia)

| | |
| --- | --- |
| Base chain | Qwen/Qwen3.5-2B-Base → [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) v11 → mia-vad-2b → mia-vad-en-2b |
| Parameters | 1,882M (`Qwen3_5ForCausalLM`; answers are read from the option-letter logits at the answer slot) |
| Weights | `final/model.safetensors`, bf16, 3.8 GB; `final/decider_config.json` holds the temperatures |
| Questions | `questions.json`: six questions; `sentiment` and `emotion` are choices, `valence`, `arousal`, `dominance`, `intensity` are scores; the same file was used in training |
| Temperatures | sentiment 1.04, scores 0.88, emotion 1.2, inherited from mia-vad-2b |
| Training data | 15,713 six-question rows (13,197 English texts, rare emotions repeated), 14,767 sentiment rows (the training set of mia-sentiment-en-2b), 5,379 replay rows of decider's general decision data |
| Training | `python -m decider.train`, 1 epoch, 460 optimizer steps of 32,768 tokens, lr 4e-6, warmup 46, half of the samples with the questions first, `none_prob 0`, bf16, seed 0; about 37 minutes on one RTX 4090 |
| Requires | `torch`, `transformers>=5` (with `qwen3_5`), `decider-ai>=1.4` |

```bash
hf download leafiy/mia-vad-en-2b --local-dir mia-vad-en-2b
(cd mia-vad-en-2b && sha256sum -c final.sha256)
```

## Usage

```python
import json
from decider.infer import Decider

d = Decider('mia-vad-en-2b/final')
questions = json.load(open('mia-vad-en-2b/questions.json', encoding='utf-8'))
schema = d.schema(questions)
answers = schema.batch(['I waited three hours and nobody even apologised.'])[0]['answers']
answers['emotion']['probabilities']   # before rescaling: anger 0.839, sadness 0.115, disgust 0.037, ...
answers['valence']['probabilities']   # {'0': ..., ..., '6': ...}
```

- **Scores are expectations.** Use the probability-weighted mean of the levels as the score; the correlations below are computed that way. Subtract 3 from valence for −3…+3.
- **Rescale the emotion probabilities.** decider applies temperature by answer type, and sentiment and emotion are both choices, so the configured choice temperature is the sentiment one (1.04). Raise the emotion probabilities to the power 1.04/1.2 and renormalise; `decider_config.json` keeps `emotion_temperature: 1.2`.
- **Large batches of mixed lengths: turn CUDA graphs off.** By default decider captures one CUDA graph per (batch size, length bucket), each holding a prefix cache of the questions. With many different lengths this fills even a 48 GB card. Before `d.schema(...)` set `from decider.schema_engine import SchemaEngine; d._se = SchemaEngine(d.eng, use_graphs=False, chat=d.chat)`; the answers do not change.

## Training data

13,197 English texts with all six labels, from real-world English documents (not distributed), GoEmotions, EmoBank, SemEval-2018 Task 1 and TweetEval. Two LLMs labelled them under a written rubric, half each. The sentiment answer is learned only where it agrees with mia-sentiment-en-2b (10,762 of 13,197 texts); otherwise only the other five questions are learned. Surprise is repeated 4 times, fear 3 times and sadness twice; after that the emotions are none 6,206, joy 2,648, disgust 1,515, sadness 1,938, anger 1,164, fear 1,614, surprise 628.

## Evaluation

Both columns are measured on the same rows with the same metrics. mia-vad-2b gets its own Chinese questions (answers mapped to English by order), mia-vad-en-2b gets the English ones.

Validation set, 922 texts held out from the labelled pool:

|  | mia-vad-2b | mia-vad-en-2b |
| --- | --- | --- |
| Sentiment accuracy | 0.786 | 0.829 |
| Emotion accuracy | 0.744 | 0.731 |
| Emotion macro-F1 | 0.632 | 0.626 |
| Valence Pearson r | 0.877 | 0.883 |
| Arousal Pearson r | 0.838 | 0.844 |
| Dominance Pearson r | 0.695 | 0.693 |
| Intensity Pearson r | 0.822 | 0.818 |

Emotion F1 of mia-vad-en-2b: joy 0.780, anger 0.609, sadness 0.689, fear 0.600, surprise 0.400, disgust 0.476, none 0.827.

Human ratings (Pearson r between the expected score and the human score, public test splits):

|  | mia-vad-2b | mia-vad-en-2b |
| --- | --- | --- |
| EmoBank valence (891 sentences) | 0.702 | 0.710 |
| EmoBank arousal (891 sentences) | 0.405 | 0.420 |
| EmoBank dominance (891 sentences) | 0.356 | 0.348 |
| SemEval-2018 valence (906 tweets) | 0.845 | 0.855 |

The sentiment question on the validation set of mia-sentiment-en-2b (1,206 rows): accuracy 0.827 for mia-vad-2b, 0.878 for mia-vad-en-2b (mia-sentiment-en-2b: 0.881). On decider's two English held-out sets of general decisions it scores 0.927 and 0.935.

## Known limits

- **Surprise is the weakest emotion** (F1 0.400) and disgust is often missed (recall 0.379).
- **The dominant emotion did not improve over mia-vad-2b** in this round (accuracy 0.744 → 0.731); the gain is in the sentiment question.
- **Dominance is hard to judge.** Its correlation is the lowest of the four scores here and on EmoBank.

## License

Apache-2.0, like Qwen3.5 and decider-2b.
