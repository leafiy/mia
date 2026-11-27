# Build the evaluation sets into $MIA_PUNCT_WORK/data/sets.jsonl.
#  locness: native essays (W&I+LOCNESS N.dev); wi: learner essays (A/B/C.dev). Every edit that changes a word
#    is applied to the source too, so the source differs from the gold only in punctuation, case, spacing and apostrophes.
#  wiki_clean: three Wikipedia articles as they are (source == gold): every change is a wrong change.
#  wiki_noise: other paragraphs of the same articles with errors put in by rule; the gold is the article text.
# Inputs: the BEA-2019 release wi+locness_v2.1.bea19.tar.gz unpacked into $MIA_PUNCT_WORK/data/, and the plain-text
# extracts of the three articles (MediaWiki API: action=query&prop=extracts&explaintext=1&titles=<name>&format=json)
# saved as $MIA_PUNCT_WORK/wiki/<name>.json.
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, key, segment

D = os.path.join(WORK, 'data')
out = open(f'{D}/sets.jsonl', 'w')
stats = {}


def emit(set_name, i, source, gold):
    out.write(json.dumps({'set': set_name, 'id': f'{set_name}-{i}', 'source': source, 'gold': gold}) + '\n')
    stats[set_name] = stats.get(set_name, 0) + 1


def widen(text, s, e):
    while s > 0 and not text[s - 1].isspace():
        s -= 1
    while e < len(text) and not text[e].isspace():
        e += 1
    return s, e


def wi_set(set_name, files):
    n = dropped = 0
    for fn in files:
        for line in open(f'{D}/wi+locness/json/{fn}'):
            doc = json.loads(line)
            text = doc['text']
            ed = [x for x in doc['edits'][0][1] if x[2] is not None]
            ed.sort(key=lambda x: (x[0], x[1]))
            if any(a[1] > b[0] for a, b in zip(ed, ed[1:])):
                dropped += 1
                continue
            word_edits = []
            for s, e, c in ed:
                ws, we = widen(text, s, e)
                if key(text[ws:s] + c + text[e:we]) != key(text[ws:we]):
                    word_edits.append((s, e, c))
            src, gold = text, text
            for s, e, c in sorted(word_edits, reverse=True):
                src = src[:s] + c + src[e:]
            for s, e, c in sorted(ed, reverse=True):
                gold = gold[:s] + c + gold[e:]
            sp, gp = src.split('\n'), gold.split('\n')
            if len(sp) != len(gp):
                dropped += 1
                continue
            for a, b in zip(sp, gp):
                if len(key(a)) < 5:
                    continue
                if key(a) != key(b):
                    dropped += 1
                    continue
                emit(set_name, n, a.strip(), b.strip())
                n += 1
    print(set_name, 'paragraphs', n, 'dropped', dropped)


wi_set('locness', ['N.dev.json'])
wi_set('wi', ['A.dev.json', 'B.dev.json', 'C.dev.json'])

# Wikipedia
paras = []
for name in ['Apollo_11', 'Chernobyl_disaster', 'Fall_of_the_Berlin_Wall']:
    d = json.load(open(os.path.join(WORK, 'wiki', f'{name}.json')))
    pages = d['query']['pages']
    page = list(pages.values())[0] if isinstance(pages, dict) else pages[0]
    for p in page['extract'].split('\n'):
        p = p.strip()
        if p and not p.startswith('=') and len(key(p)) >= 25:
            paras.append(p)
random.seed(7)
random.shuffle(paras)
paras = paras[:240]
for i, p in enumerate(paras[:120]):
    emit('wiki_clean', i, p, p)

ABBR = {'mr', 'mrs', 'ms', 'dr', 'st', 'vs', 'etc', 'no', 'jr', 'sr', 'u.s', 'e.g', 'i.e'}
COMMON = set('the this that these those it he she they we in on at after before by however but there a an as during when '
             'while his her their its following according although because some many most other both one two three all '
             'for with from since if then also later soon this'.split())


def inject(p, rnd):
    """Put punctuation, case and apostrophe errors into a clean paragraph."""
    t = p
    # contractions lose their apostrophe; its/it's swapped
    t = re.sub(r"\b(\w+)n't\b", lambda m: m.group(1) + "nt" if rnd.random() < 0.5 else m.group(0), t)
    t = re.sub(r"\bit's\b", lambda m: 'its' if rnd.random() < 0.5 else m.group(0), t)
    t = re.sub(r"\bits\b", lambda m: "it's" if rnd.random() < 0.2 else m.group(0), t)
    # possessive 's loses its apostrophe
    t = re.sub(r"\b([A-Za-z]+)'s\b", lambda m: m.group(1) + 's' if rnd.random() < 0.3 else m.group(0), t)
    res = []
    spans, gaps = segment(t)
    words = [t[s:e] for s, e in spans]
    for i, w in enumerate(words):
        g = gaps[i]
        if i > 0:
            prev = words[i - 1].lower()
            if re.fullmatch(r', ', g):
                r = rnd.random()
                if r < 0.15:
                    g = ' '                     # comma dropped
                elif r < 0.19:
                    g = ' , '                   # space before comma
                elif r < 0.22 and not (prev[-1:].isdigit() and w[:1].isdigit()):
                    g = ','                     # no space after comma
                elif r < 0.24:
                    g = '，'                    # full-width comma
            elif re.fullmatch(r'\. ', g) and prev not in ABBR and len(prev) > 1 and w[:1].isupper():
                # a writer lowercases a common word after a wrong break, not a name
                low = w[0].lower() + w[1:] if w.lower() in COMMON else w
                r = rnd.random()
                if r < 0.06:
                    g, w = ', ', low            # comma splice
                elif r < 0.09:
                    g, w = ' ', low             # run-on
                elif r < 0.13:
                    w = low                     # sentence start lowercased
                elif r < 0.15:
                    g = ' . '                   # space before the period
                elif r < 0.17:
                    g = '.. '                   # doubled period
            elif g == ' ' and rnd.random() < 0.012 and prev not in ('the', 'a', 'an', 'of', 'to'):
                g = ', '                        # comma where none belongs
        res.append(g + w)
    res.append(gaps[-1])
    return ''.join(res)


rnd = random.Random(11)
for i, p in enumerate(paras[120:240]):
    src = inject(p, rnd)
    if key(src) != key(p):
        continue
    emit('wiki_noise', i, src, p)

out.close()
print(stats)
