#!/usr/bin/env python3
"""Download one file from a Hugging Face repo into a ComfyUI models folder, wherever it sits in the repo.

  python comfyui/fetch_model.py Comfy-Org/Krea-2 krea2_raw_bf16.safetensors ~/ComfyUI/models/diffusion_models
"""
import os
import shutil
import sys

from huggingface_hub import hf_hub_download, list_repo_files

repo, name, dst = sys.argv[1:4]
target = os.path.join(dst, name)
if os.path.exists(target):
    print('already there:', target)
    sys.exit(0)
path = next((f for f in list_repo_files(repo) if f.split('/')[-1] == name), None)
if path is None:
    sys.exit(f'{name} not found in {repo}')
os.makedirs(dst, exist_ok=True)
tmp_dir = os.path.join(dst, '.gcmp_download')
tmp = hf_hub_download(repo, path, local_dir=tmp_dir)
shutil.move(tmp, target)
shutil.rmtree(tmp_dir, ignore_errors=True)
print('downloaded', path, '->', target)
