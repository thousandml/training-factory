"""Compare the base model's loss in BF16 and NF4 (no training), and list what bitsandbytes put
in 4-bit. Run from training/:

    python diag_nf4.py MODEL DATA.jsonl bf16
    python diag_nf4.py MODEL DATA.jsonl nf4
    python diag_nf4.py MODEL DATA.jsonl nf4 --skip gate,router     # also keep these in 16-bit
"""
import argparse
import collections
import json
import re
import sys

import torch

sys.path.insert(0, '.')
import model_presets  # noqa: E402
import multi_gpu  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('data')
p.add_argument('mode', choices=['bf16', 'nf4'])
p.add_argument('--skip', default='', help='extra module names to keep out of NF4 (comma list)')
p.add_argument('--n', type=int, default=16)
a = p.parse_args()

extra = [s for s in a.skip.split(',') if s]
if extra:
    base = model_presets.nf4_skip_modules
    model_presets.nf4_skip_modules = lambda mt: base(mt) + extra

model, tok = multi_gpu.load_hf(a.model, dtype=torch.bfloat16, mode='single', nf4=a.mode == 'nf4')
model.eval()

kinds = collections.Counter()
for n, m in model.named_modules():
    if type(m).__name__ in ('Linear4bit', 'Linear'):
        kinds[(type(m).__name__, re.sub(r'\.\d+\.', '.N.', n))] += 1
print('linear layers (type, name pattern, count):')
for (t, n), c in sorted(kinds.items(), key=lambda kv: kv[0][1]):
    print(f'  {t:10s} {n}  x{c}')


def text_of(row):
    if 'messages' in row:
        return tok.apply_chat_template(row['messages'], tokenize=False)
    if 'text' in row:
        return row['text']
    msgs = [{'role': 'user', 'content': (row.get('instruction', '') + '\n' + row.get('input', '')).strip()},
            {'role': 'assistant', 'content': row.get('output', '')}]
    return tok.apply_chat_template(msgs, tokenize=False)


losses = []
dev = next(p.device for p in model.parameters() if p.device.type == 'cuda')
with open(a.data) as f, torch.no_grad():
    for i, line in enumerate(f):
        if i >= a.n:
            break
        ids = tok(text_of(json.loads(line)), return_tensors='pt', truncation=True, max_length=1024).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(**ids, labels=ids['input_ids'], use_cache=False)
        losses.append(float(out.loss))
print(f'{a.mode}{" skip=" + a.skip if a.skip else ""}: mean loss over {len(losses)} examples = '
      f'{sum(losses) / len(losses):.3f}')
