#!/usr/bin/env python3
"""Build the train/eval folders (images + metadata.csv) for train_moss_image.py.

From a folder of images, with captions in same-name .txt files (kohya style) or one
fixed caption for every image:
  python training/diffusion/prepare_moss_data.py --from_folder my_images --out data/mychar \
      --caption "a photo of sks person"          # used when an image has no .txt

From a Hugging Face dataset:
  python training/diffusion/prepare_moss_data.py --hf_dataset diffusers/dog-example \
      --caption "a photo of sks dog" --out data/dog
  python training/diffusion/prepare_moss_data.py --hf_dataset <name> --text_column text \
      --limit 200 --out data/style

Writes <out>/train and <out>/eval, each with images and metadata.csv (image,prompt).
The eval split is held out from training and used for the fixed-noise validation loss.
"""
import argparse
import csv
import random
from pathlib import Path

from PIL import Image

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def from_folder(folder, caption):
    items = []
    for f in sorted(Path(folder).rglob('*')):
        if f.suffix.lower() not in EXTS:
            continue
        txt = f.with_suffix('.txt')
        prompt = txt.read_text().strip() if txt.exists() else caption
        if not prompt:
            raise SystemExit(f'{f}: no .txt caption and no --caption given')
        items.append((Image.open(f).convert('RGB'), prompt))
    return items


def from_hf(name, split, image_column, text_column, caption, limit):
    from datasets import load_dataset
    ds = load_dataset(name, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    items = []
    for row in ds:
        img = row[image_column]
        img = img.convert('RGB') if hasattr(img, 'convert') else Image.open(img).convert('RGB')
        prompt = str(row[text_column]).strip() if text_column else caption
        if not prompt:
            raise SystemExit('no caption: pass --text_column or --caption')
        items.append((img, prompt))
    return items


def write(items, folder, max_side):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / 'metadata.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['image', 'prompt'])
        for i, (img, prompt) in enumerate(items):
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.LANCZOS)
            name = f'{i:05d}.png'
            img.save(folder / name)
            w.writerow([name, prompt])


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--from_folder')
    src.add_argument('--hf_dataset')
    p.add_argument('--out', required=True)
    p.add_argument('--caption', default='', help='caption for images without their own text')
    p.add_argument('--split', default='train')
    p.add_argument('--image_column', default='image')
    p.add_argument('--text_column', default=None)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--eval_count', type=int, default=None,
                   help='held-out images (default: 10%%, at least 1, at most 20)')
    p.add_argument('--max_side', type=int, default=1536)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    items = (from_folder(a.from_folder, a.caption) if a.from_folder else
             from_hf(a.hf_dataset, a.split, a.image_column, a.text_column, a.caption, a.limit))
    if len(items) < 2:
        raise SystemExit(f'need at least 2 images, found {len(items)}')
    random.Random(a.seed).shuffle(items)
    n_eval = a.eval_count if a.eval_count is not None else min(20, max(1, len(items) // 10))
    out = Path(a.out)
    write(items[n_eval:], out / 'train', a.max_side)
    write(items[:n_eval], out / 'eval', a.max_side)
    print(f'{len(items) - n_eval} train / {n_eval} eval images -> {out}/train, {out}/eval')
    print(f'next: DATA={out}/train EVAL={out}/eval bash training/diffusion/run_moss_compare.sh')


if __name__ == '__main__':
    main()
