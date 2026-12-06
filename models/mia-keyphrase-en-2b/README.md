# mia-keyphrase-en-2b

Keyphrase extraction for English: give it a passage of about 200 words or fewer and it returns up to 10 keyphrases, copied verbatim from the passage, most important first.

This is the English version of [mia-keyphrase-2b](https://modelscope.cn/models/leafiy2/mia-keyphrase-2b). On 290 held-out passages 99.4% of its phrases are verbatim in the passage, and it finds 78% of the reference's top three phrases exactly.

Weights: [Hugging Face](https://huggingface.co/leafiy/mia-keyphrase-en-2b) · configs and evaluation files: [GitHub](https://github.com/leafiy/mia-keyphrase-en-2b) · the Chinese Mia series: [leafiy/mia](https://github.com/leafiy/mia)

| | |
| --- | --- |
| Base chain | Qwen/Qwen3.5-2B → mia-keyphrase-2b → mia-keyphrase-en-2b |
| Architecture | `Qwen3_5ForConditionalGeneration`; low-rank adapters r=32 (alpha 64) on the text backbone, merged into the weights |
| Weights | `final/model.safetensors`, bf16, 4.4 GB; prompt template in `final/keyphrase-config.json` |
| Training data | 5,800 English passages labelled by an LLM, 200 more held out for dev; sources: real-world English documents (not distributed), OpenKP, KP20k, KPTimes, Inspec, SemEval-2017 Task 10. For KP20k and KPTimes passages, the authors' or editors' keyphrases that appear verbatim and do not overlap the LLM's are appended, up to 10 in all |
| Training | 3 epochs, lr 1e-4, batch 8, bf16; about 19 minutes on one RTX 3080 |
| Speed | 9.7 passages/s on one RTX 3080 (bf16, batch 16, `transformers` generate) |
| Requires | `torch`, `transformers>=5` (with `qwen3_5`) |

```bash
hf download leafiy/mia-keyphrase-en-2b --local-dir mia-keyphrase-en-2b
(cd mia-keyphrase-en-2b && sha256sum -c final.sha256)
```

## Usage

```python
import json, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

path = "mia-keyphrase-en-2b/final"
tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
cfg = json.load(open(f"{path}/keyphrase-config.json", encoding="utf-8"))
text = "The city will convert three downtown parking garages into affordable housing, adding about 400 units by 2028."
msg = [{"role": "user", "content": cfg["user_template"].format(text=text)}]
enc = tok([tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False, tokenize=False)],
          return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

The output is compact JSON. For the sentence above: `{"keyphrases":["downtown parking garages","affordable housing","city"]}`.

## Evaluation

290 held-out passages with a non-empty reference, compared with the labelling model's keyphrases. mia-keyphrase-2b gets its own Chinese prompt, mia-keyphrase-en-2b gets the English one.

|  | mia-keyphrase-2b | mia-keyphrase-en-2b |
| --- | --- | --- |
| Output is valid JSON | 1.000 | 1.000 |
| Keyphrases per passage | 7.84 | 8.11 |
| Keyphrases verbatim in the passage | 0.933 | 0.994 |
| Precision (either phrase contains the other) | 0.710 | 0.811 |
| Recall (either phrase contains the other) | 0.650 | 0.762 |
| Precision (exact) | 0.593 | 0.704 |
| Recall (exact) | 0.550 | 0.674 |
| Reference top-3 found exactly | 0.651 | 0.778 |

F1@5 against the original keyphrases of the public test passages (lower-cased, only the original phrases that appear verbatim in the passage):

| Source | Passages | mia-keyphrase-2b | mia-keyphrase-en-2b |
| --- | --- | --- | --- |
| Inspec | 40 | 0.449 | 0.442 |
| KP20k | 40 | 0.214 | 0.244 |
| KPTimes | 40 | 0.253 | 0.300 |
| OpenKP | 60 | 0.261 | 0.289 |
| SemEval-2017 Task 10 | 20 | 0.222 | 0.269 |

## Known limits

- **It only extracts.** Original keyphrases that do not appear in the passage (common in KP20k and KPTimes) can never be matched.
- **Long documents:** training passages were at most about 220 words; split longer documents into passages of about 200 words.

## License

Apache-2.0, like Qwen3.5.
