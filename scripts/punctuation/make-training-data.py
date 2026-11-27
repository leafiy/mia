# Build the tagger's training data from clean paragraphs with errors put in by rule.
# usage: python make-training-data.py <out_dir> <n_wiki> <n_edu> <n_web> [seed] [clean_share]
# Corpus: the first parquet shard of each source in $MIA_PUNCT_WORK/corpus/ — wiki0.parquet (wikimedia/wikipedia
# 20231101.en/train-00000-of-00041), edu0.parquet (HuggingFaceFW/fineweb-edu sample/10BT/000_00000) and web0.parquet
# (HuggingFaceFW/fineweb sample/10BT/000_00000). Run build-eval-sets.py first: paragraphs that share an eight-word
# run with the evaluation texts are left out.
# mia-punctuation-en-140m: stage 1 used lower error rates (r 0.3-1.6, every comma dropped with 0.30 r, comma splices
# 0.06 r, run-ons 0.04 r, hyphens 0.3 r) and clean_share 0.12; stage 2 is this script as it is, 500000 800000 800000 29 0.06.
import json
import os
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, '..', '..', 'models', 'mia-punctuation-en-140m'))
from common import WORK, segment  # noqa: E402
from mia_punctuation import ABBR, fix_rules as fix  # noqa: E402
from tagger_common import case_class, gap_class, word_last_tokens  # noqa: E402

C = os.path.join(WORK, 'corpus')
MODEL = 'Horizon-Labs/punctuation-restoration-small'
MAX_TOKENS = 256
EXCLUDE_TITLES = {'Apollo 11', 'Chernobyl disaster', 'Fall of the Berlin Wall'}
out_dir, n_wiki, n_edu, n_web = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 13
CLEAN_SHARE = float(sys.argv[6]) if len(sys.argv) > 6 else 0.12
os.makedirs(out_dir, exist_ok=True)

# eight-word shingles of the evaluation texts: a training paragraph sharing one is dropped
EVAL_SHINGLES = set()
for line in open(os.path.join(WORK, 'data', 'sets.jsonl')):
    it = json.loads(line)
    w = re.findall(r"\w+", it['gold'].lower())
    for i in range(len(w) - 7):
        EVAL_SHINGLES.add(' '.join(w[i:i + 8]))


def good(p):
    words = p.split()
    if not 15 <= len(words) <= 180:
        return False
    if p[-1] not in '.?!' or not p[0].isupper():
        return False
    letters = sum(c.isalpha() for c in p)
    if letters < 0.7 * len(p) or sum(c.isascii() for c in p) < 0.98 * len(p):
        return False
    if sum(c.isupper() for c in p) > 0.15 * letters:
        return False
    if re.search(r'https?://|www\.|@|\|', p) or p.count('(') != p.count(')'):
        return False
    w = re.findall(r"\w+", p.lower())
    return not any(' '.join(w[i:i + 8]) in EVAL_SHINGLES for i in range(0, len(w) - 7, 4))


def paragraphs(path, limit, kind, seed):
    rnd = random.Random(seed)
    out = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=['text'] + (['title'] if kind == 'wiki' else [])):
        cols = batch.to_pydict()
        for i, text in enumerate(cols['text']):
            if kind == 'wiki' and cols['title'][i] in EXCLUDE_TITLES:
                continue
            paras = [p.strip() for p in text.split('\n') if p.strip()]
            # a few paragraphs per document, so the data is spread over many documents
            rnd.shuffle(paras)
            took = 0
            for p in paras:
                if took < 3 and good(p):
                    out.append(p)
                    took += 1
            if len(out) >= limit:
                return out
    return out


CACHE = f'{C}/paragraphs.{n_wiki}.{n_edu}.{n_web}.json'
if os.path.exists(CACHE):
    texts = json.load(open(CACHE))
else:
    print('reading', flush=True)
    texts = paragraphs(f'{C}/wiki0.parquet', n_wiki, 'wiki', 1) + paragraphs(f'{C}/edu0.parquet', n_edu, 'edu', 2) \
        + paragraphs(f'{C}/web0.parquet', n_web, 'web', 3)
    json.dump(texts, open(CACHE, 'w'))
print('paragraphs', len(texts), flush=True)

# how a word is written inside a sentence: lowercase mostly (a common word) or capitalized mostly (a name)
low, cap = Counter(), Counter()
for p in texts[::5]:
    for m in re.finditer(r"(?<=[a-z,] )([A-Za-z][a-z']+)", p):
        w = m.group(1)
        (low if w[0].islower() else cap)[w.lower()] += 1
COMMON = {w for w, n in low.items() if n >= 20 and n > 20 * cap[w]}
NAMES = {w for w, n in cap.items() if n >= 20 and n > 20 * low[w]}
print('common', len(COMMON), 'names', len(NAMES), flush=True)
TRIGGERS = {'that', 'because', 'and', 'but', 'which', 'to', 'if', 'when', 'so', 'or', 'as', 'since', 'while', 'who'}
CONJ = {'but', 'and', 'so', 'yet', 'or', 'which', 'who', 'although', 'though', 'while', 'whereas', 'especially',
        'including', 'such'}
LINKING = {'however', 'therefore', 'moreover', 'furthermore', 'instead', 'meanwhile', 'nevertheless', 'consequently',
           'thus', 'hence', 'example', 'instance', 'fact', 'course', 'addition', 'contrast', 'particular', 'general',
           'short', 'summary', 'conclusion', 'fortunately', 'unfortunately', 'firstly', 'secondly', 'finally', 'lastly',
           'overall', 'additionally', 'indeed', 'otherwise', 'besides', 'similarly', 'likewise', 'today', 'though',
           'too', 'perhaps', 'ideally', 'obviously', 'clearly', 'surprisingly', 'yes', 'no', 'well', 'now', 'then'}


def noisy(gold, rnd):
    """Errors a writer makes in punctuation and case; the words stay the same."""
    spans, gaps = segment(gold)
    words = [gold[s:e] for s, e in spans]
    gaps = list(gaps)
    n = len(words)
    r = rnd.uniform(0.5, 2.0)

    def lower(i):
        if words[i].lower() in COMMON and words[i][1:].islower():
            words[i] = words[i][0].lower() + words[i][1:]

    since = 0                       # words since the sentence began
    for i in range(1, n + 1):       # gaps[i] is the gap after word i-1
        g = gaps[i]
        last = i == n
        prev = words[i - 1]
        since += 1
        nxt = words[i].lower() if not last else ''
        if g == ', ':
            # the commas writers leave out most: after an opening phrase, around a linking word, before a clause
            targeted = since <= 6 or prev.lower() in LINKING or nxt in LINKING or nxt in CONJ
            if rnd.random() < min(0.95, (0.55 if targeted else 0.25) * r):
                gaps[i] = ' '
        elif g == '. ' and not last and words[i][:1].isupper() and prev.lower() not in ABBR and len(prev) > 1:
            x = rnd.random()
            if x < 0.12 * r:
                gaps[i] = ', '
                lower(i)
            elif x < 0.18 * r:
                gaps[i] = ' '
                lower(i)
        elif last and g == '.' and rnd.random() < 0.25 * r:
            gaps[i] = ''
        elif g.strip() == '?' and rnd.random() < 0.4 * r:
            gaps[i] = g.replace('?', '.')
        elif g.strip() == '!' and rnd.random() < 0.2 * r:
            gaps[i] = g.replace('!', '.')
        elif g == '; ' and rnd.random() < 0.5 * r:
            gaps[i] = ', ' if rnd.random() < 0.7 else ' '
        elif g == ': ' and rnd.random() < 0.2 * r:
            gaps[i] = ', ' if rnd.random() < 0.5 else ' '
        elif g == '-' and rnd.random() < 0.5 * r:
            gaps[i] = ' '
        elif g == ' ' and not last:
            p = 0.004 * r * (6 if words[i].lower() in TRIGGERS else 1)
            if prev.lower() not in ('the', 'a', 'an', 'of', 'to', 'in') and rnd.random() < p:
                gaps[i] = ', '
        if re.search(r'[.?!]', gaps[i]):
            since = 0
    for i, w in enumerate(words):
        lw = w.lower()
        if w[:1].isupper() and w[1:].islower() and lw in NAMES and gaps[i].strip() in ('', ',') and i > 0:
            if rnd.random() < 0.08 * r:
                words[i] = lw
        elif w.islower() and lw in COMMON and gaps[i].strip() == '' and i > 0 and rnd.random() < 0.006 * r:
            words[i] = w[0].upper() + w[1:]
    if words and rnd.random() < 0.08 * r and words[0][1:].islower():
        words[0] = words[0][0].lower() + words[0][1:]
    out = gaps[0]
    for w, g in zip(words, gaps[1:]):
        out += w + g
    return out


_tok = None


def encode(job):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    idx, gold = job
    rnd = random.Random(idx * 7919 + SEED)
    gold = fix(gold)
    src = gold if rnd.random() < CLEAN_SHARE else fix(noisy(gold, rnd))
    s_spans, s_gaps = segment(src)
    g_spans, g_gaps = segment(gold)
    if len(s_spans) != len(g_spans):
        return None
    enc = _tok(src, add_special_tokens=False, return_offsets_mapping=True)
    ids = [_tok.cls_token_id] + enc['input_ids'][:MAX_TOKENS - 2] + [_tok.sep_token_id]
    last = word_last_tokens(enc['offset_mapping'], [e for s, e in s_spans], MAX_TOKENS - 2)
    gap_lab = np.full(len(ids), -100, dtype=np.int8)
    case_lab = np.full(len(ids), -100, dtype=np.int8)
    n = len(s_spans)
    for i, k in enumerate(last):
        if k is None:
            continue
        sw, gw = src[s_spans[i][0]:s_spans[i][1]], gold[g_spans[i][0]:g_spans[i][1]]
        if sw.lower() != gw.lower():
            return None
        sc, gc = gap_class(s_gaps[i + 1], i == n - 1), gap_class(g_gaps[i + 1], i == n - 1)
        if sc is not None and gc is not None:
            gap_lab[k + 1] = gc
        if sw[:1].isalpha():
            case_lab[k + 1] = case_class(sw, gw)
    return np.array(ids, dtype=np.int32), gap_lab, case_lab


if __name__ == '__main__':
    for i in range(6):
        g = fix(texts[i * 997 % len(texts)])
        print('GOLD :', g[:400])
        print('NOISY:', fix(noisy(g, random.Random(i)))[:400])
        print()
    rnd = random.Random(5)
    order = list(range(len(texts)))
    rnd.shuffle(order)
    jobs = [(i, texts[i]) for i in order]
    dev_n = 5000
    with Pool(20) as pool:
        res = [r for r in pool.imap(encode, jobs, chunksize=500) if r is not None]
    print('examples', len(res), flush=True)
    for name, part in (('dev', res[:dev_n]), ('train', res[dev_n:])):
        lens = np.array([len(r[0]) for r in part], dtype=np.int32)
        np.savez(f'{out_dir}/{name}.npz', lens=lens, ids=np.concatenate([r[0] for r in part]),
                 gap=np.concatenate([r[1] for r in part]), case=np.concatenate([r[2] for r in part]))
        print(name, len(part), 'tokens', int(lens.sum()), flush=True)
    # a look at the labels
    g = np.concatenate([r[1] for r in res[dev_n:dev_n + 50000]])
    c = np.concatenate([r[2] for r in res[dev_n:dev_n + 50000]])
    print('gap label counts', np.unique(g[g >= 0], return_counts=True))
    print('case label counts', np.unique(c[c >= 0], return_counts=True))
    json.dump({'common': len(COMMON), 'names': len(NAMES)}, open(f'{out_dir}/info.json', 'w'))
