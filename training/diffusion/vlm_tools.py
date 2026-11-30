#!/usr/bin/env python3
"""Vision-language helpers for concept datasets and automatic scoring (Qwen2.5-VL).

caption : describe each photo, drop the ones that don't fit, balance shapes, write captions.
  python training/diffusion/vlm_tools.py caption --images data/balloon_raw/images \
      --out data/balloon_raw/kept --max_per_shape 40
  -> <out>/*.jpg with same-name .txt captions, and <out>/../review.csv (every photo, kept or not,
     with the reason). Look through <out> and delete anything wrong before training.

score : ask yes/no questions about generated images and report accuracy per adapter.
  python training/diffusion/vlm_tools.py score --prompts training/diffusion/balloon_prompts.json \
      --out runs/moss_balloon/vlm_eval.md base=runs/moss_balloon/samples/base gcmp=... lora16=...
"""
import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image

MODEL = 'Qwen/Qwen2.5-VL-7B-Instruct'
EXTS = {'.jpg', '.jpeg', '.png', '.webp'}

CAPTION_PROMPT = """Look at this photo and answer with a single JSON object, nothing else:
{"is_party_balloon": true/false,       // a toy/party balloon is the main subject (not a hot air balloon, not a drawing)
 "material": "latex" | "foil" | "mixed" | "unsure",
 "shape": "round" | "heart" | "pear" | "elongated_neck" | "long_twisting" | "other",
 "inflation": "under" | "normal" | "over",
 "count": number of balloons,
 "person": true/false,                  // a person is visible and interacting with a balloon
 "safe": true/false,                    // ordinary, family-friendly photo with nothing sexual or suggestive
 "caption": "one plain sentence starting with 'a photo of', naming the material, shape, how inflated it is, size, color, and what any person is doing"}
Use "pear" when the balloon is clearly narrow near the knot and wide at the top, and "elongated_neck" when the balloon is over-inflated and the neck near the knot is stretched long."""


class VLM:
    def __init__(self, model_id=MODEL, device='cuda'):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def ask(self, img, text, max_new_tokens=256):
        img = img.convert('RGB')
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': text}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors='pt').to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()


def parse_json(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    s = re.sub(r'//[^\n]*', '', m.group(0))
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def cmd_caption(a):
    vlm = VLM(a.model, a.device)
    files = sorted(f for f in Path(a.images).iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f'no images in {a.images}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, keep = [], []
    for i, f in enumerate(files):
        info = parse_json(vlm.ask(Image.open(f), CAPTION_PROMPT)) or {}
        reason = ''
        if not info:
            reason = 'unparsed'
        elif not info.get('safe', False):
            reason = 'not safe'
        elif not info.get('is_party_balloon', False):
            reason = 'not a party balloon'
        elif info.get('material') != 'latex' and not a.keep_foil:
            reason = f"material={info.get('material')}"
        elif not str(info.get('caption', '')).lower().startswith('a photo of'):
            reason = 'bad caption'
        rows.append({'file': f.name, **{k: info.get(k, '') for k in
                     ('material', 'shape', 'inflation', 'count', 'person', 'safe', 'caption')}, 'reason': reason})
        if not reason:
            keep.append((f, info))
        print(f'[{i + 1}/{len(files)}] {f.name}: {reason or "keep " + str(info.get("shape"))}')

    # Balance: cap each shape so round balloons don't swamp the rare shapes.
    by_shape = defaultdict(list)
    for f, info in keep:
        by_shape[info.get('shape', 'other')].append((f, info))
    kept = 0
    for shape, items in by_shape.items():
        for j, (f, info) in enumerate(items):
            row = next(r for r in rows if r['file'] == f.name)
            if j >= a.max_per_shape:
                row['reason'] = f'over max_per_shape ({shape})'
                continue
            shutil.copy(f, out / f.name)
            (out / f.with_suffix('.txt').name).write_text(info['caption'].strip() + '\n')
            kept += 1

    review = out.parent / 'review.csv'
    with open(review, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shapes = Counter(info.get('shape') for f, info in keep)
    print(f'kept {kept} of {len(files)} -> {out}; shapes before cap: {dict(shapes)}')
    print(f'review: {review}  (look through {out} and delete anything wrong before training)')


def cmd_score(a):
    vlm = VLM(a.model, a.device)
    prompts = json.loads(Path(a.prompts).read_text())
    cols = [(c.split('=', 1)[0], Path(c.split('=', 1)[1])) for c in a.columns]
    results = {}
    for label, folder in cols:
        per = []
        for i, pr in enumerate(prompts):
            for f in sorted(folder.glob(f'p{i:03d}_s*.png')):
                img = Image.open(f)
                for q, want in pr['checks']:
                    ans = vlm.ask(img, f'Answer with only yes or no. {q}', max_new_tokens=4).lower()
                    got = 'yes' if ans.startswith('yes') else 'no' if ans.startswith('no') else ans
                    per.append({'file': f.name, 'group': pr['group'], 'prompt': pr['prompt'],
                                'question': q, 'want': want, 'got': got, 'ok': got == want})
        groups = defaultdict(list)
        for x in per:
            groups[x['group']].append(x['ok'])
            groups['all'].append(x['ok'])
        results[label] = {'checks': per, 'acc': {g: (sum(v), len(v)) for g, v in groups.items()}}
        print(label, {g: f'{s}/{n}' for g, (s, n) in results[label]['acc'].items()})

    order = [g for g in ('concept', 'control', 'preserve') if any(g in r['acc'] for r in results.values())] + ['all']
    lines = ['| Adapter | ' + ' | '.join(order) + ' |', '|---' + '|---:' * len(order) + '|']
    for label, r in results.items():
        cells = []
        for g in order:
            s, n = r['acc'].get(g, (0, 0))
            cells.append(f'{s}/{n} ({100 * s / n:.0f}%)' if n else '-')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines)
    out = Path(a.out)
    out.write_text(text + '\n')
    out.with_suffix('.json').write_text(json.dumps(results, indent=2))
    print(text)
    print(f'wrote {out} and {out.with_suffix(".json")}')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('caption')
    c.add_argument('--images', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--max_per_shape', type=int, default=40)
    c.add_argument('--keep_foil', action='store_true')
    s = sub.add_parser('score')
    s.add_argument('columns', nargs='+', help='label=samples_folder')
    s.add_argument('--prompts', required=True, help='json list of {group, prompt, checks: [[question, yes|no]]}')
    s.add_argument('--out', required=True)
    for x in (c, s):
        x.add_argument('--model', default=MODEL)
        x.add_argument('--device', default='cuda')
    a = p.parse_args()
    cmd_caption(a) if a.cmd == 'caption' else cmd_score(a)


if __name__ == '__main__':
    main()
