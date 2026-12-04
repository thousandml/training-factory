#!/usr/bin/env python3
"""Find CQ record files (.pt) that are truncated or corrupt (e.g. written while the disk was
full) and, with --delete, remove them so the next run quantizes those matrices again.

    python tools/check_cq_records.py /workspace/quantized/Ergo-CQ-4bit [--delete]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from build_convert_upload import _preflight_torch_record_file  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('output')
p.add_argument('--delete', action='store_true')
a = p.parse_args()
qdir = Path(a.output) / 'quantization_data'
files = sorted(qdir.glob('*.pt'))
stale = sorted(qdir.glob('*.tmp'))


def check(path):
    try:
        _preflight_torch_record_file(path)
        return None
    except Exception as exc:   # noqa: BLE001
        return path, str(exc)


with ThreadPoolExecutor(16) as pool:
    bad = [r for r in pool.map(check, files) if r]
print(f'{len(files)} records checked: {len(bad)} bad, {len(stale)} leftover .tmp files')
for path, err in bad[:20]:
    print(f'  {path.name}: {err}')
if a.delete:
    for path in [b[0] for b in bad] + stale:
        path.unlink()
    print('deleted' if bad or stale else 'nothing to delete')
