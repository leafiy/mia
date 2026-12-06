# mia-evidence-en-2b

Why does a sentence sound positive or negative? Given an English short text and its overall attitude (positive / negative / neutral, for example from [mia-sentiment-en-2b](https://huggingface.co/leafiy/mia-sentiment-en-2b)), mia-evidence-en-2b returns the words that carry the attitude and the way it is expressed:

- evidence words: up to 5, copied verbatim from the text, each with its contribution to this sentence, one of 28 word tags and its inherent polarity;
- expression pattern: one of 12 (direct statement, negation flip, irony reversal, intensified, contrast, neutral statement, concession and turn, rhetorical question, conditional urging, discourse opener, idiom as a whole, objective state report), whether a truth negation is present, and the pivot phrase.

This is the English version of [mia-evidence-2b](https://modelscope.cn/models/leafiy2/mia-evidence-2b). On 399 held-out texts it agrees with the labelling model on 80% of expression patterns and picks evidence at precision 0.899 / recall 0.839; 99.7% of its evidence words are verbatim in the text.

Weights: [Hugging Face](https://huggingface.co/leafiy/mia-evidence-en-2b) · configs and evaluation files: [GitHub](https://github.com/leafiy/mia-evidence-en-2b) · the Chinese Mia series: [leafiy/mia](https://github.com/leafiy/mia)

| | |
| --- | --- |
| Base chain | Qwen/Qwen3.5-2B → mia-evidence-2b → mia-evidence-en-2b |
| Architecture | `Qwen3_5ForConditionalGeneration`; low-rank adapters r=32 (alpha 64) on the text backbone, merged into the weights |
| Weights | `final/model.safetensors`, bf16, 4.4 GB; prompt template, tags and patterns in `final/evidence-config.json` |
| Training data | 5,746 English texts labelled by an LLM, 200 more held out for dev; sources: Tweet Sentiment Extraction, real-world English documents (not distributed), ASTE-V2, DynaSent, Amazon Reviews 2023, Yelp reviews |
| Training | 3 epochs, lr 1e-4, batch 16, bf16; about 10 minutes on one RTX 3080 |
| Speed | 9.2 texts/s on one RTX 3080 (bf16, batch 32, `transformers` generate) |
| Requires | `torch`, `transformers>=5` (with `qwen3_5`) |

```bash
hf download leafiy/mia-evidence-en-2b --local-dir mia-evidence-en-2b
(cd mia-evidence-en-2b && sha256sum -c final.sha256)
```

## Usage

```python
import json, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

path = "mia-evidence-en-2b/final"
tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(f"{path}/evidence-config.json", encoding="utf-8"))
msg = [{"role": "user", "content": cfg["user_template"].format(text="The room was clean, but the staff could not care less.", sentiment="negative")}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

The output is compact JSON. For the sentence above:

```json
{"evidence":[{"word":"clean","contribution":"positive","reason":{"tag":"positive adjective","polarity":"positive"}},{"word":"but","contribution":"negative","reason":{"tag":"concession and turn","polarity":"neutral"}},{"word":"could not care less","contribution":"negative","reason":{"tag":"idiomatic structure","polarity":"negative"}}],"logic":{"pattern":"concession and turn","negation":true,"pivot":"the staff could not care less"}}
```

## Evaluation

399 held-out texts, compared with the labelling model's answers; the overall attitude given as input is the labelling model's too. mia-evidence-2b gets its own Chinese prompt (names mapped to English by order), mia-evidence-en-2b gets the English one.

|  | mia-evidence-2b | mia-evidence-en-2b |
| --- | --- | --- |
| Output is valid JSON | 1.000 | 1.000 |
| Evidence words found verbatim in the text | 0.989 | 0.997 |
| Evidence precision (character overlap) | 0.757 | 0.899 |
| Evidence recall (character overlap) | 0.834 | 0.839 |
| Evidence recall (exact words) | 0.526 | 0.634 |
| Tag agreement on exact words | 0.611 | 0.791 |
| Contribution agreement on exact words | 0.915 | 0.940 |
| Expression pattern agreement | 0.539 | 0.802 |
| Negation agreement | 0.935 | 0.965 |
| Pivot overlap | 0.812 | 0.860 |

## Known limits

- **Recall of exact words is lower than character-overlap recall** (0.634 against 0.839): the model often takes a slightly longer or shorter span than the reference.
- **The attitude is an input.** A wrong attitude leads to evidence for the wrong side; pair it with a sentiment model.

## License

Apache-2.0, like Qwen3.5.
