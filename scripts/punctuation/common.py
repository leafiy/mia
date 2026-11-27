# Shared pieces of the English punctuation-correction evaluation.
import json
import os
import re
import unicodedata

# A "word": letters or digits, with apostrophes inside it and . , : between two digits (3.5, 1,000, 10:30).
WORD_RE = re.compile(r"[^\W_](?:[^\W_]|['’](?=[^\W_])|(?<=\d)[.,:](?=\d))*")

WORK = os.environ.get('MIA_PUNCT_WORK', 'work')   str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"', '…': '...'})


def norm(s):
    return unicodedata.normalize('NFC', s).translate(_NORM)


def segment(text):
    """-> (word spans, gaps): gaps[i] is the text before word i, gaps[n] the text after the last word."""
    spans = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
    gaps, prev = [], 0
    for s, e in spans:
        gaps.append(text[prev:s])
        prev = e
    gaps.append(text[prev:])
    return spans, gaps


def key(text):
    """What must stay the same: the words, without case or apostrophes."""
    return [norm(text[s:e]).replace("'", "").lower() for s, e in segment(text)[0]]


def _gap_norm(g, edge):
    g = re.sub(r'\s+', ' ', norm(g))
    return g.strip() if edge else g


def positions(text):
    """{('g', i): gap, ('w', i): word} normalized, for comparing two versions of the same words."""
    spans, gaps = segment(text)
    out = {}
    for i, g in enumerate(gaps):
        out[('g', i)] = _gap_norm(g, i == 0 or i == len(gaps) - 1)
    for i, (s, e) in enumerate(spans):
        out[('w', i)] = norm(text[s:e])
    return out


def edits(src, out):
    """Positions where out differs from src, with out's value. None when the words differ."""
    if key(src) != key(out):
        return None
    a, b = positions(src), positions(out)
    return {k: b[k] for k in a if a[k] != b[k]}


def kind(src_val, new_val, pos):
    """A coarse kind for an edit, for the breakdown."""
    if pos[0] == 'w':
        if src_val.replace("'", "") == new_val.replace("'", "") and src_val != new_val and src_val.lower() == new_val.lower():
            return 'apostrophe'
        if src_val.lower() == new_val.lower():
            return 'case'
        return 'apostrophe'
    a, b = src_val, new_val
    if a.replace(' ', '') == b.replace(' ', ''):
        return 'spacing'
    for marks, name in (('.?!', 'sentence end'), (',', 'comma'), (';:', 'semicolon/colon'), ('"\'', 'quote'), ('-—–', 'hyphen/dash'), ('()[]', 'bracket')):
        if sum(a.count(m) for m in marks) != sum(b.count(m) for m in marks):
            return name
    return 'other'


def score(items, outputs):
    """items: [{id, source, gold}], outputs: {id: text}. Strict TP: same position, same value."""
    tp = fp = fn = det = 0
    bad = 0
    by_kind = {}
    for it in items:
        src, gold = it['source'], it['gold']
        out = outputs.get(it['id'], src)
        g = edits(src, gold)
        h = edits(src, out)
        if h is None:
            bad += 1
            h = {}
        sp = positions(src)
        for k, v in h.items():
            kd = kind(sp[k], v, k)
            rec = by_kind.setdefault(kd, [0, 0, 0])
            if g.get(k) == v:
                tp += 1
                rec[0] += 1
            else:
                fp += 1
                rec[1] += 1
            if k in g:
                det += 1
        for k, v in g.items():
            if h.get(k) != v:
                fn += 1
                by_kind.setdefault(kind(sp[k], v, k), [0, 0, 0])[2] += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f05 = (1.25 * p * r / (0.25 * p + r)) if p + r else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'P': round(p, 3), 'R': round(r, 3), 'F0.5': round(f05, 3),
            'word_changed': bad, 'by_kind': by_kind}


def load_items(path=None):
    path = path or os.path.join(WORK, 'data', 'sets.jsonl')
    sets = {}
    with open(path) as f:
        for line in f:
            it = json.loads(line)
            sets.setdefault(it['set'], []).append(it)
    return sets


def word_count(items):
    return sum(len(key(it['source'])) for it in items)
