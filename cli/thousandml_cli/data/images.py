"""Image + caption datasets for the image-model adapters (ComfyUI / AI Toolkit / Kohya layout:
one image and a same-name .txt caption per example, plus metadata.jsonl)."""
import hashlib
import json
import os
import shutil

from .common import clean_text, die, get_field, say
from .sources import IMG_EXT, ext, list_files, read_table


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def collect(src, p):
    """[(image_path, caption_or_None)] from a folder with .txt sidecars, a metadata.jsonl,
    or a CSV/JSON table with image and caption columns."""
    files = list_files(src)
    tables = [f for f in files if ext(f) in ('.csv', '.tsv', '.jsonl', '.json')
              and os.path.basename(f) != 'metadata.jsonl' or os.path.basename(f) == p.get('table')]
    meta = [f for f in files if os.path.basename(f) == 'metadata.jsonl']
    items = []
    if meta or (tables and p.get('image_field')):
        table = meta[0] if meta else tables[0]
        root = os.path.dirname(table)
        img_f, cap_f = p.get('image_field', 'file_name'), p.get('caption_field', 'text')
        for r in read_table(table):
            path = get_field(r, img_f) or get_field(r, 'file') or get_field(r, 'image')
            if not path:
                continue
            full = path if os.path.isabs(path) else os.path.join(root, path)
            items.append((full, get_field(r, cap_f) or get_field(r, 'caption')))
        return items
    for f in files:
        if ext(f) in IMG_EXT:
            side = os.path.splitext(f)[0] + '.txt'
            cap = None
            if os.path.exists(side):
                with open(side, encoding='utf-8-sig') as fh:
                    cap = fh.read()
            items.append((f, cap))
    return items


def build(src, out, p, endpoint=None, limit=None, dry=False):
    """Write the caption dataset. Returns (stats, preview)."""
    items = collect(src, p)
    if not items:
        die(f'no images found in {src}')
    fixed, trigger = p.get('caption'), (p.get('trigger') or '').strip()
    max_side = int(p.get('max_side') or 0)
    stats, preview, seen = {'images found': len(items)}, [], set()
    if not dry:
        os.makedirs(out, exist_ok=True)
    if max_side and not dry:
        import importlib.util
        if importlib.util.find_spec('PIL') is None:
            die('resizing needs Pillow: pip install pillow (or drop --set max_side=...)')
    meta_rows, n = [], 0
    for path, cap in items:
        if limit and n >= limit:
            break
        if not os.path.exists(path):
            stats['missing image files'] = stats.get('missing image files', 0) + 1
            continue
        digest = _sha(path)
        if digest in seen:
            stats['duplicates removed'] = stats.get('duplicates removed', 0) + 1
            continue
        seen.add(digest)
        cap = clean_text(cap) if cap else None
        if not cap and fixed:
            cap = fixed
        if not cap and endpoint is not None:
            from .llm import caption
            cap = caption(endpoint, path, p.get('caption_prompt'))
            stats['auto-captioned'] = stats.get('auto-captioned', 0) + 1
        if not cap:
            stats['skipped: no caption'] = stats.get('skipped: no caption', 0) + 1
            continue
        if trigger and not cap.lower().startswith(trigger.lower()):
            cap = f'{trigger}, {cap}'
        n += 1
        name = f'{n:05d}{ext(path)}'
        if len(preview) < 3:
            preview.append({'image': os.path.basename(path), 'caption': cap})
        if dry:
            continue
        dest = os.path.join(out, name)
        if max_side:
            from PIL import Image
            with Image.open(path) as im:
                if max(im.size) > max_side:
                    im = im.convert('RGB') if im.mode not in ('RGB', 'RGBA') else im
                    im.thumbnail((max_side, max_side))
                    im.save(dest)
                    stats['resized'] = stats.get('resized', 0) + 1
                else:
                    shutil.copy2(path, dest)
        else:
            shutil.copy2(path, dest)
        with open(os.path.splitext(dest)[0] + '.txt', 'w', encoding='utf-8') as f:
            f.write(cap + '\n')
        meta_rows.append({'file_name': name, 'text': cap})
    if not dry:
        with open(os.path.join(out, 'metadata.jsonl'), 'w', encoding='utf-8') as f:
            for r in meta_rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        say(f'{len(meta_rows)} image/caption pairs -> {out}')
    stats['examples'] = n
    if n < 10:
        say('note: image adapters usually want at least 10-20 images of the concept.')
    return stats, preview
