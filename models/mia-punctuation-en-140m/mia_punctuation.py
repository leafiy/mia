"""Mia English punctuation corrector, built on mia-punctuation-en-140m (https://github.com/leafiy/mia).

Fixes the punctuation of English text that already has punctuation: commas, sentence breaks and end marks,
capital letters, apostrophes in contractions, hyphens between words, and the spaces around marks.
It never adds, drops or changes a word.

    from mia_punctuation import Corrector
    correct = Corrector("mia-punctuation-en-140m/final")
    correct("The well known market closes at six , on sundays it doesnt open at all")
    # "The well-known market closes at six. On Sundays it doesn't open at all."

Three steps: rules fix what a rule can fix without guessing; the tagger predicts, for every word, the mark that
follows it (none , . ? ! : ; or a hyphen to the next word) and whether its first letter changes case; the rules run
again for the capitals and spaces those changes call for. Give it one paragraph at a time.
"""
import re

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

GAP_LABELS = ["", ",", ".", "?", "!", ":", ";", "-"]
# a word: letters or digits, with apostrophes inside it and . , : between two digits (3.5, 1,000, 10:30)
WORD_RE = re.compile(r"[^\W_](?:[^\W_]|['’](?=[^\W_])|(?<=\d)[.,:](?=\d))*")
SIMPLE_GAP = re.compile(r"^\s*([,.?!:;]?)\s*$")

# ── rules ──────────────────────────────────────────────────────────────────────────────────────────────────────

ABBR = frozenset({
    'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'mt', 'rev', 'hon', 'gen', 'gov', 'sen', 'rep',
    'capt', 'col', 'lt', 'sgt', 'cpl', 'adm', 'pres', 'supt',
    'vs', 'etc', 'cf', 'al', 'approx', 'est', 'dept', 'univ', 'assn', 'bros', 'inc', 'ltd', 'co', 'corp',
    'fig', 'figs', 'vol', 'vols', 'ch', 'sec', 'p', 'pp', 'ed', 'eds', 'ref', 'refs', 'ca', 'no', 'nos',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct', 'nov', 'dec',
    'ie', 'eg', 'viz', 'ibid', 'op', 'cit', 'ff', 'nb', 'ps',
    'e.g', 'i.e', 'u.s', 'u.k', 'u.n', 'e.u', 'a.m', 'p.m', 'ph.d', 'b.a', 'm.a', 'b.sc', 'm.sc', 'd.c',
})
# contractions written without the apostrophe that are not words of their own (cant, wont, its, were, ill are)
CONTRACTIONS = {
    'dont': "don't", 'doesnt': "doesn't", 'didnt': "didn't", 'isnt': "isn't", 'wasnt': "wasn't", 'arent': "aren't",
    'werent': "weren't", 'havent': "haven't", 'hasnt': "hasn't", 'hadnt': "hadn't", 'couldnt': "couldn't",
    'shouldnt': "shouldn't", 'wouldnt': "wouldn't", 'mustnt': "mustn't", 'neednt': "needn't", 'aint': "ain't",
    'im': "I'm", 'ive': "I've", 'youre': "you're", 'theyre': "they're", 'youve': "you've", 'theyve': "they've",
    'weve': "we've", 'youll': "you'll", 'theyll': "they'll", 'itll': "it'll", 'thats': "that's",
    'theres': "there's", 'whats': "what's", 'wheres': "where's", 'whos': "who's", 'hes': "he's", 'shes': "she's",
    'heres': "here's", 'couldve': "could've", 'wouldve': "would've", 'shouldve': "should've",
}
_CONTRACTION_RE = re.compile(r"(?<![\w'’.@/-])(" + '|'.join(CONTRACTIONS) + r")(?![\w'’@/-]|\.\w)", re.IGNORECASE)
_FULLWIDTH = str.maketrans({'，': ',', '。': '.', '！': '!', '？': '?', '；': ';', '：': ':', '（': '(', '）': ')'})
_L = r"[^\W\d_]"


def _contraction(m):
    w = m.group(1)
    rep = CONTRACTIONS[w.lower()]
    if w.isupper() and len(w) > 2:
        return rep.upper()
    if w[0].isupper() and rep[0].islower():
        return rep[0].upper() + rep[1:]
    return rep


def _is_link(text, i):
    """Is position i inside a run of non-space characters that looks like an address?"""
    s = i
    while s > 0 and not text[s - 1].isspace():
        s -= 1
    e = i
    while e < len(text) and not text[e].isspace():
        e += 1
    run = text[s:e].lower()
    return '@' in run or '://' in run or run.startswith('www.') or re.search(r'\.(com|org|net|edu|gov|io)\b', run)


def _word_before(text, i):
    m = re.search(r"([A-Za-z.]+)$", text[max(0, i - 12):i])
    return m.group(1) if m else ''


def fix_rules(text):
    """The errors a rule can fix without guessing."""
    # a full-width mark carries its own spacing: the ASCII mark gets a space after it
    t = re.sub(r"([，。！？；：])(?=[^\s，。！？；：）”’])", r"\1 ", text).translate(_FULLWIDTH)
    # space before , ; : ! ? and a lone period (not ... and not a decimal like .5)
    t = re.sub(r"(?<=[^\W_])[ \t]+([,;!?]|:(?!\d)|\.(?![.\d]))(?=\s|$|[\"'”’)\]])", r"\1", t)
    # the space on the wrong side of a mark: deaths ,i think
    t = re.sub(r"(?<=[^\W_])[ \t]+([,;!?])(?=[^\W\d_])", r"\1 ", t)
    # doubled , ; : and exactly two periods
    t = re.sub(r"([,;:])\1+", r"\1", t)
    t = re.sub(r"(?<!\.)\.\.(?!\.)", ".", t)
    # missing space after , ; ! ? between letters (not inside numbers, not in addresses)
    t = re.sub(rf"(?<={_L})([,;!?])(?={_L})", lambda m: m.group(1) if _is_link(t, m.start()) else m.group(1) + ' ', t)
    # missing space after a period between a lowercase word and a capitalized one: end.Next
    t = re.sub(r"(?<=[a-z]{2})\.(?=[A-Z][a-z])",
               lambda m: '.' if _is_link(t, m.start()) or _word_before(t, m.start()).lower() in ABBR else '. ', t)

    def cap(m):
        before = _word_before(t, m.start())
        w = before.lower().rstrip('.')
        if m.group(1) == '.' and (w in ABBR or '.' in w or (len(w) == 1 and before[-1:].isupper())):
            return m.group(0)
        # "Really?" she asked: a mark inside quotes or brackets does not end the outer sentence
        if m.group(2) or t[m.start() - 1:m.start()] in ('(', '['):
            return m.group(0)
        return m.group(1) + m.group(2) + m.group(3) + m.group(4) + m.group(5).upper()

    # a capital letter after a sentence end; the word must end at a space or a mark (not doi:10..., not a file name)
    t = re.sub(r"(?<!\.)([.!?])([\"'”’)\]]*)(\s+)([\"'“‘(\[]*)([a-z])(?=[a-z]*(?:[\s,;!?]|\.(?!\w)|$))", cap, t)
    # the first word of the text
    t = re.sub(r"^([\"'“‘(\[]*)([a-z])(?=[a-z]*[\s,.;:!?])", lambda m: m.group(1) + m.group(2).upper(), t)
    # the pronoun I
    t = re.sub(r"(?<![\w.'’\-])i(?=(?:['’](?:m|ve|ll|d))?(?![\w\-]|\.\w))", "I", t)
    # contractions missing their apostrophe
    return _CONTRACTION_RE.sub(_contraction, t)


# ── tagger ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _gap_class(gap, last):
    """The mark a gap holds, or None when it holds anything else (quotes, brackets, dashes, '...', several marks)."""
    if gap == "-":
        return 7
    m = SIMPLE_GAP.match(gap)
    if not m or (not last and not gap):
        return None
    return GAP_LABELS.index(m.group(1))


class Corrector:
    def __init__(self, model_dir, device="cpu", chunk_tokens=400, overlap_tokens=50, end_if_capital=0.25):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).eval().to(device)
        self.device = device
        self.chunk, self.overlap = chunk_tokens, overlap_tokens
        self.end_if_capital = end_if_capital

    @torch.no_grad()
    def predict(self, text, word_ends):
        """(gap label, case label, probability of a sentence end in the gap) at the last token of each word;
        a long text goes in overlapping windows."""
        tok = self.tokenizer
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        labels = [None] * len(ids)
        n_gap = len(GAP_LABELS)
        start = 0
        while start < len(ids):
            end = min(len(ids), start + self.chunk)
            keep_to = end if end == len(ids) else end - self.overlap
            x = torch.tensor([[tok.cls_token_id] + ids[start:end] + [tok.sep_token_id]], device=self.device)
            logits = self.model(input_ids=x).logits[0, 1:-1]
            gap, case = logits[:, :n_gap].argmax(-1).tolist(), logits[:, n_gap:].argmax(-1).tolist()
            end = torch.softmax(logits[:, :n_gap].float(), -1)[:, 2:5].sum(-1).tolist()   # . ? !
            for k in range(start, keep_to):
                labels[k] = (gap[k - start], case[k - start], end[k - start])
            if end == len(ids):
                break
            start = keep_to
        by_end = {e: k for k, (s, e) in enumerate(offsets) if e > s}
        out, j = [], 0
        for we in word_ends:
            k = by_end.get(we)
            if k is None:
                while offsets[j][1] < we:
                    j += 1
                k = j
            out.append(labels[k])
        return out

    def __call__(self, text):
        text = fix_rules(text)
        spans = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
        if not spans:
            return text
        words = [text[s:e] for s, e in spans]
        gaps = [text[:spans[0][0]]] + [text[e:spans[i + 1][0]] for i, (s, e) in enumerate(spans[:-1])] \
            + [text[spans[-1][1]:]]
        n = len(words)
        predicted = self.predict(text, [e for s, e in spans])
        for i, (gap, case, _) in enumerate(predicted):
            last = i == n - 1
            now = _gap_class(gaps[i + 1], last)
            if now is not None and gap != now:
                space = "" if gaps[i + 1] == "-" else re.sub(r"\S", "", gaps[i + 1])
                mark = GAP_LABELS[gap]
                gaps[i + 1] = "-" if mark == "-" else mark + (space or ("" if last else " "))
        for i, (gap, case, _) in enumerate(predicted):
            word = words[i]
            if case == 1 and word.islower():
                # a capital where no sentence ends: a new sentence if the model also thought of one here, else a name
                plain = i > 0 and gaps[i] != "-" and _gap_class(gaps[i], False) is not None
                if plain and not re.search(r"[.?!]", gaps[i]) and predicted[i - 1][2] >= self.end_if_capital:
                    gaps[i] = "." + (re.sub(r"\S", "", gaps[i]) or " ")
                words[i] = word[0].upper() + word[1:]
            elif case == 2 and word[:1].isupper() and (len(word) == 1 or word[1:].islower()) and word != "I" \
                    and not word.startswith("I'"):
                words[i] = word[0].lower() + word[1:]
        return fix_rules(gaps[0] + "".join(w + g for w, g in zip(words, gaps[1:])))


if __name__ == "__main__":
    import sys
    corrector = Corrector(sys.argv[1])
    for paragraph in sys.stdin.read().split("\n"):
        print(corrector(paragraph) if paragraph.strip() else paragraph)
