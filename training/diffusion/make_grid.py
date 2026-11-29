#!/usr/bin/env python3
"""Side-by-side comparison of sample folders from generate_moss_image.py.

  python training/diffusion/make_grid.py --out compare.jpg \
      base=samples/base lora16=samples/lora16 lora32=samples/lora32 gcmp=samples/gcmp

One row per image (same prompt and seed), one column per folder, labelled with the
folder name and its adapter size. Also writes compare.md with the size and timing table.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('columns', nargs='+', help='label=folder')
    p.add_argument('--out', default='compare.jpg')
    p.add_argument('--cell', type=int, default=384, help='cell size in pixels')
    p.add_argument('--max_rows', type=int, default=12)
    a = p.parse_args()

    cols = [(c.split('=', 1)[0], Path(c.split('=', 1)[1])) for c in a.columns]
    names = sorted(f.name for f in cols[0][1].glob('p*_s*.png'))[:a.max_rows]
    if not names:
        raise SystemExit(f'no images in {cols[0][1]}')
    head, s = 40, a.cell
    grid = Image.new('RGB', (s * len(cols), head + s * len(names)), 'white')
    draw = ImageDraw.Draw(grid)
    rows = []
    for j, (label, folder) in enumerate(cols):
        info = json.loads((folder / 'timing.json').read_text()) if (folder / 'timing.json').exists() else {}
        size = f" ({info['size_mb']} MB)" if 'size_mb' in info else ''
        draw.text((j * s + 8, 12), label + size, fill='black')
        rows.append((label, info))
        for i, name in enumerate(names):
            f = folder / name
            if f.exists():
                grid.paste(Image.open(f).convert('RGB').resize((s, s)), (j * s, head + i * s))
    grid.save(a.out, quality=90)

    md = ['| Adapter | Size (MB) | Load (s) | s / image |', '|---|---:|---:|---:|']
    for label, info in rows:
        md.append(f"| {label} | {info.get('size_mb', '-')} | {info.get('load_seconds', '-')} | "
                  f"{info.get('seconds_per_image', '-')} |")
    Path(a.out).with_suffix('.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
