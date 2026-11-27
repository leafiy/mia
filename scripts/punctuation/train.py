# Train the punctuation tagger: the restoration model's encoder and head, a new classifier with 8 gap classes and
# 3 case classes (one linear layer, logits split in two). One pass over the data on one GPU.
# usage: python train.py <data_dir> <out_dir> [epochs] [lr] [base model or folder]
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger_common import CASE_LABELS, GAP_LABELS, N_GAP  # noqa: E402

data_dir, out_dir = sys.argv[1], sys.argv[2]
epochs = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 5e-5
base = sys.argv[5] if len(sys.argv) > 5 else 'Horizon-Labs/punctuation-restoration-small'
TOKENS_PER_BATCH = 24000
dev = torch.device('cuda:0')
torch.manual_seed(0)
random.seed(0)


def load(name):
    z = np.load(f'{data_dir}/{name}.npz')
    lens = z['lens']
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return lens, starts, z['ids'], z['gap'], z['case']


def batches(lens, shuffle):
    order = np.argsort(lens, kind='stable')
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, int(lens[i]))
        if cur and w * (len(cur) + 1) > TOKENS_PER_BATCH:
            out.append(cur)
            cur, w = [], int(lens[i])
        cur.append(int(i))
        width = w
    if cur:
        out.append(cur)
    if shuffle:
        random.shuffle(out)
    return out


def collate(sel, lens, starts, ids, gap, case):
    width = int(max(lens[i] for i in sel))
    x = np.zeros((len(sel), width), dtype=np.int64)
    m = np.zeros((len(sel), width), dtype=np.int64)
    yg = np.full((len(sel), width), -100, dtype=np.int64)
    yc = np.full((len(sel), width), -100, dtype=np.int64)
    for r, i in enumerate(sel):
        s, n = starts[i], lens[i]
        x[r, :n] = ids[s:s + n]
        m[r, :n] = 1
        yg[r, :n] = gap[s:s + n]
        yc[r, :n] = case[s:s + n]
    return [torch.from_numpy(a).to(dev, non_blocking=True) for a in (x, m, yg, yc)]


id2label = {i: f'gap:{l or "none"}' for i, l in enumerate(GAP_LABELS)}
id2label.update({N_GAP + i: f'case:{l}' for i, l in enumerate(CASE_LABELS)})
model = AutoModelForTokenClassification.from_pretrained(
    base, num_labels=len(id2label), id2label=id2label,
    label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True).to(dev)
model.train()

tr = load('train')
dv = load('dev')
train_batches = batches(tr[0], True)
dev_batches = batches(dv[0], False)
total = int(len(train_batches) * epochs)
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
print(f'train examples {len(tr[0])} batches/epoch {len(train_batches)} steps {total}', flush=True)


@torch.no_grad()
def evaluate():
    model.eval()
    stats = {'gap_changes': [0, 0, 0], 'case_changes': [0, 0, 0], 'loss': 0.0}
    n = 0
    for sel in dev_batches:
        x, m, yg, yc = collate(sel, *dv)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(input_ids=x, attention_mask=m).logits.float()
        stats['loss'] += (ce(lg[..., :N_GAP].reshape(-1, N_GAP), yg.reshape(-1)) +
                          ce(lg[..., N_GAP:].reshape(-1, len(CASE_LABELS)), yc.reshape(-1))).item()
        n += 1
        pg = lg[..., :N_GAP].argmax(-1)
        pc = lg[..., N_GAP:].argmax(-1)
        # how well it finds the gaps whose gold differs from the input is measured on the eval sets; here: accuracy
        for pred, gold, key in ((pg, yg, 'gap_changes'), (pc, yc, 'case_changes')):
            ok = gold >= 0
            stats[key][0] += int((pred[ok] == gold[ok]).sum())
            stats[key][1] += int(ok.sum())
    model.train()
    return {'loss': round(stats['loss'] / n, 4), 'gap_acc': round(stats['gap_changes'][0] / stats['gap_changes'][1], 5),
            'case_acc': round(stats['case_changes'][0] / stats['case_changes'][1], 5)}


step, t0, run_loss = 0, time.time(), 0.0
order = (train_batches * math.ceil(epochs))[:total]
for sel in order:
    x, m, yg, yc = collate(sel, *tr)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lg = model(input_ids=x, attention_mask=m).logits.float()
    loss = ce(lg[..., :N_GAP].reshape(-1, N_GAP), yg.reshape(-1)) + \
        ce(lg[..., N_GAP:].reshape(-1, len(CASE_LABELS)), yc.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    run_loss += loss.item()
    if step % 200 == 0:
        print(f'step {step}/{total} loss {run_loss / 200:.4f} lr {sched.get_last_lr()[0]:.2e} '
              f'{(time.time() - t0) / step:.3f}s/step', flush=True)
        run_loss = 0.0
    if step % 2000 == 0 or step == total:
        print('dev', step, evaluate(), flush=True)
    if step % 4000 == 0 or step == total:
        model.save_pretrained(out_dir)
model.save_pretrained(out_dir)
json.dump({'steps': step, 'seconds': round(time.time() - t0)}, open(f'{out_dir}/train_info.json', 'w'))
print('done', step, round(time.time() - t0), 's', flush=True)
