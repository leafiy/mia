# Score mia_punctuation.Corrector on the evaluation sets (build-eval-sets.py), one paragraph per call, and time it.
# usage: python evaluate.py <model folder with mia_punctuation.py and final/> [threads] [device]
import os
import sys
import time

import torch

sys.path.insert(0, sys.argv[1])
from mia_punctuation import Corrector  # noqa: E402

torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
from common import load_items, score, segment, word_count  # noqa: E402

correct = Corrector(os.path.join(sys.argv[1], 'final'), device=sys.argv[3] if len(sys.argv) > 3 else 'cpu')
for set_name, items in load_items().items():
    t0 = time.time()
    outs = {it['id']: correct(it['source']) for it in items}
    dt = time.time() - t0
    r = score(items, outs)
    words = sum(len(segment(it['source'])[0]) for it in items)
    print(f'{set_name:11s} precision={r["P"]:.3f} recall={r["R"]:.3f} false edits={r["fp"]} '
          f'({1000 * r["fp"] / words:.1f} per 1,000 words) words changed={r["word_changed"]} '
          f'words/s={round(word_count(items) / dt)}', flush=True)
