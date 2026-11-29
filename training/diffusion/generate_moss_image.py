#!/usr/bin/env python3
"""Generate MOSS-Image samples with no adapter, a GCMP adapter, or a LoRA file.

  python training/diffusion/generate_moss_image.py --prompts prompts.txt --out samples/gcmp \
      --gcmp adapters/moss-gcmp/epoch-4
  python training/diffusion/generate_moss_image.py --prompts prompts.txt --out samples/lora32 \
      --lora adapters/moss-lora32/epoch-4.safetensors
  python training/diffusion/generate_moss_image.py --prompts prompts.txt --out samples/base

Every run uses the same prompts and seeds, so images line up for side-by-side comparison
(make_grid.py). Writes timing.json with the adapter load time and seconds per image.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import moss_gcmp  # noqa: E402


def read_prompts(path):
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    return [ln for ln in lines if ln and not ln.startswith('#')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', default='openmoss/MOSS-Image-Base')
    p.add_argument('--prompts', required=True, help='text file, one prompt per line')
    p.add_argument('--out', required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--gcmp', help='GCMP adapter folder (adapter_config.json + adapter_model.safetensors)')
    g.add_argument('--lora', help='LoRA .safetensors file from train_moss_image.py --adapter lora')
    p.add_argument('--lora_alpha', type=float, default=1.0)
    p.add_argument('--seeds', default='0,1', help='comma-separated seeds, one image per prompt per seed')
    p.add_argument('--height', type=int, default=1024)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--cfg_scale', type=float, default=3.0)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    from diffsynth.pipelines.moss_image import MOSSImagePipeline
    pipe = MOSSImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=a.device,
                                             model_configs=moss_gcmp.model_configs(a.model_id),
                                             tokenizer_config=moss_gcmp.tokenizer_config(a.model_id))
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    t0 = time.time()
    if a.gcmp:
        moss_gcmp.load_gcmp(pipe.dit, a.gcmp)
        pipe.dit.to(a.device)
        adapter = {'type': 'gcmp', 'path': a.gcmp}
    elif a.lora:
        pipe.load_lora(pipe.dit, a.lora, alpha=a.lora_alpha)
        adapter = {'type': 'lora', 'path': a.lora}
    else:
        adapter = {'type': 'none'}
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    adapter['load_seconds'] = round(time.time() - t0, 3)
    if 'path' in adapter:
        adapter['size_mb'] = round(moss_gcmp.file_size_mb(adapter['path']), 2)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = read_prompts(a.prompts)
    seeds = [int(s) for s in a.seeds.split(',')]
    times = []
    for i, prompt in enumerate(prompts):
        for seed in seeds:
            t = time.time()
            image = pipe(prompt, height=a.height, width=a.width, seed=seed,
                         num_inference_steps=a.steps, cfg_scale=a.cfg_scale)
            times.append(time.time() - t)
            image.save(out / f'p{i:03d}_s{seed}.png')
    (out / 'prompts.json').write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + '\n')
    info = {**adapter, 'images': len(times), 'seconds_per_image': round(sum(times) / max(len(times), 1), 2),
            'height': a.height, 'width': a.width, 'steps': a.steps, 'cfg_scale': a.cfg_scale, 'seeds': seeds}
    (out / 'timing.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
