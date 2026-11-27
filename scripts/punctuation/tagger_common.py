# Labels of the punctuation tagger, shared by data building, training and evaluation.
# For each word the tagger predicts the mark in the gap after it and what happens to the word's first letter.
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import segment  # noqa: E402

GAP_LABELS = ['', ',', '.', '?', '!', ':', ';', '-']   # '' = a plain space (or nothing at the end); '-' = joined by a hyphen
CASE_LABELS = ['keep', 'upper', 'lower']
N_GAP, N_CASE = len(GAP_LABELS), len(CASE_LABELS)
_SIMPLE = re.compile(r'^\s*([,.?!:;]?)\s*$')


def gap_class(gap, last):
    """The class of a gap, or None when the gap holds anything else (quotes, brackets, dashes, '...', several marks)."""
    if gap == '-':
        return 7
    m = _SIMPLE.match(gap)
    if not m:
        return None
    if not last and not m.group(1) and not gap:
        return None          # two words with nothing between them cannot be
    return GAP_LABELS.index(m.group(1))


def case_class(src_word, gold_word):
    if src_word[:1] == gold_word[:1]:
        return 0
    return 1 if gold_word[:1].isupper() else 2


def word_last_tokens(offsets, word_ends, limit):
    """Index of the token that ends each word (or covers its last character); None past `limit` tokens."""
    by_end = {}
    for k, (s, e) in enumerate(offsets):
        if e > s:
            by_end[e] = k
    out, j = [], 0
    for we in word_ends:
        k = by_end.get(we)
        if k is None:
            while j < len(offsets) and offsets[j][1] < we:
                j += 1
            k = j if j < len(offsets) else None
        out.append(k if k is not None and k < limit else None)
    return out
