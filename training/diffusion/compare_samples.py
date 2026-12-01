#!/usr/bin/env python3
"""How close are two sets of generated images? (same prompts and seeds, same file names)

  python training/diffusion/compare_samples.py --ref lora32=runs/x/samples/lora32 \
      base=runs/x/samples/base converted=runs/x/samples/gcmp_from_lora32

For every folder, against the reference folder, per image pair:
  pixel : mean absolute pixel difference (0-255, lower = closer; 0 = identical)
  dino  : DINOv2 image-embedding cosine similarity (1.0 = same content; higher = closer)
Including the base model shows the scale: a converted adapter should be much closer to
the reference than the base model is.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', required=True, help='label=folder')
    p.add_argument('columns', nargs='+', help='label=folder')
    p.add_argument('--out', default=None, help='markdown file (default: <ref folder>/../compare_<ref>.md)')
    p.add_argument('--emb_model', default='facebook/dinov2-base')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(a.emb_model)
    model = AutoModel.from_pretrained(a.emb_model).to(a.device).eval()

    @torch.no_grad()
    def emb(img):
        x = proc(images=img, return_tensors='pt').to(a.device)
        return torch.nn.functional.normalize(model(**x).last_hidden_state[:, 0].float(), dim=-1)[0]

    ref_label, ref_dir = a.ref.split('=', 1)
    ref_dir = Path(ref_dir)
    names = sorted(f.name for f in ref_dir.glob('p*_s*.png'))
    ref_imgs = {n: Image.open(ref_dir / n).convert('RGB') for n in names}
    ref_emb = {n: emb(im) for n, im in ref_imgs.items()}

    rows, detail = [], {}
    for col in a.columns:
        label, folder = col.split('=', 1)
        px, sim, per = [], [], {}
        for n in names:
            f = Path(folder) / n
            if not f.exists():
                continue
            im = Image.open(f).convert('RGB')
            r = ref_imgs[n].resize(im.size) if ref_imgs[n].size != im.size else ref_imgs[n]
            d = float(np.abs(np.asarray(im, dtype=np.float32) - np.asarray(r, dtype=np.float32)).mean())
            s = float(emb(im) @ ref_emb[n])
            px.append(d), sim.append(s)
            per[n] = {'pixel': round(d, 2), 'dino': round(s, 4)}
        detail[label] = per
        if px:
            rows.append((label, len(px), np.mean(px), np.mean(sim), np.min(sim)))

    lines = [f'Compared with **{ref_label}** (same prompts and seeds)', '',
             '| Images | n | Pixel difference (lower = closer) | DINO similarity (higher = closer) | Lowest DINO |',
             '|---|---:|---:|---:|---:|']
    for label, n, d, s, smin in rows:
        lines.append(f'| {label} | {n} | {d:.1f} | {s:.3f} | {smin:.3f} |')
    text = '\n'.join(lines)
    out = Path(a.out) if a.out else ref_dir.parent / f'compare_{ref_label}.md'
    out.write_text(text + '\n')
    out.with_suffix('.json').write_text(json.dumps(detail, indent=2))
    print(text)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
