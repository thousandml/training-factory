#!/usr/bin/env python3
"""Download openly licensed photos from Openverse (Creative Commons search) for a dataset.

  python training/diffusion/fetch_openverse.py --out data/balloon_raw \
      --query "latex balloon" --query "heart shaped latex balloon" --per_query 60

Writes <out>/images/*.jpg and <out>/attribution.csv (source page, creator, license),
skipping images that are too small or already downloaded. Mature results are excluded.
Use --commercial to keep only licenses that allow commercial use and modification.
"""
import argparse
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = 'https://api.openverse.org/v1/images/'
UA = {'User-Agent': 'training-factory-dataset-fetch/1.0 (https://github.com/thousandml/training-factory)'}


def get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search(q, page, page_size, commercial):
    params = {'q': q, 'page': page, 'page_size': page_size, 'mature': 'false'}
    if commercial:
        params['license_type'] = 'commercial,modification'
    for attempt in range(4):
        try:
            return json.loads(get(API + '?' + urllib.parse.urlencode(params)))
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited: back off
                time.sleep(15 * (attempt + 1))
                continue
            if e.code in (400, 401) and page > 1:
                return {'results': []}  # anonymous users only get the first pages
            raise
    return {'results': []}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--query', action='append', required=True)
    p.add_argument('--per_query', type=int, default=60)
    p.add_argument('--min_side', type=int, default=512)
    p.add_argument('--commercial', action='store_true')
    a = p.parse_args()

    out = Path(a.out)
    img_dir = out / 'images'
    img_dir.mkdir(parents=True, exist_ok=True)
    att_path = out / 'attribution.csv'
    seen = set()
    if att_path.exists():
        with open(att_path) as fh:
            seen = {row['openverse_id'] for row in csv.DictReader(fh)}
    new_file = not att_path.exists()
    fh = open(att_path, 'a', newline='')
    w = csv.writer(fh)
    if new_file:
        w.writerow(['file', 'openverse_id', 'query', 'title', 'creator', 'license', 'license_version', 'source_page'])

    for q in a.query:
        got, page = 0, 1
        while got < a.per_query and page <= 10:
            res = search(q, page, 20, a.commercial).get('results', [])
            if not res:
                break
            for r in res:
                if got >= a.per_query:
                    break
                if r['id'] in seen:
                    continue
                seen.add(r['id'])
                if min(r.get('width') or 0, r.get('height') or 0) and min(r['width'], r['height']) < a.min_side:
                    continue
                try:
                    img = Image.open(io.BytesIO(get(r['url']))).convert('RGB')
                except Exception as e:  # dead links are common
                    print(f'  skip {r["id"]}: {type(e).__name__}')
                    continue
                if min(img.size) < a.min_side:
                    continue
                name = hashlib.sha1(r['id'].encode()).hexdigest()[:12] + '.jpg'
                img.save(img_dir / name, quality=95)
                w.writerow([name, r['id'], q, r.get('title', ''), r.get('creator', ''), r.get('license', ''),
                            r.get('license_version', ''), r.get('foreign_landing_url', '')])
                fh.flush()
                got += 1
            page += 1
            time.sleep(1.0)
        print(f'{q!r}: {got} images')
    fh.close()
    print(f'total images in {img_dir}: {len(list(img_dir.glob("*.jpg")))}')


if __name__ == '__main__':
    main()
