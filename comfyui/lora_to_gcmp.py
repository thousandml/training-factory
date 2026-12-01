#!/usr/bin/env python3
"""Convert LoRAs you already have into GCMP adapters, using a running ComfyUI.

  python comfyui/lora_to_gcmp.py --comfy_dir ~/ComfyUI --ckpt sd_xl_base_1.0.safetensors \
      --lora my_character.safetensors --prompts my_prompts.txt

A LoRA and a GCMP adapter learn the same thing through different weights, so the numbers can't be
translated directly. This copies the LoRA's behaviour instead, without its training data:
  1. the LoRA generates an image for every prompt and seed (saved with the prompt as caption),
  2. ComfyUI's Train LoRA node trains a GCMP adapter on those images,
  3. the result is saved as models/loras/<lora name>_gcmp.safetensors.

Prompts: the LoRA's trigger words in many scenes, poses and styles, plus a few plain prompts
without the trigger (so GCMP also learns what the LoRA leaves alone). 20-40 prompts x 2-4 seeds
is a good start. Pass several --lora to convert a whole folder with the same prompts.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_comfyui_test import Comfy, saved_files  # noqa: E402
from workflows import generate_workflow, train_workflow  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--comfy_dir', required=True)
    p.add_argument('--url', default='http://127.0.0.1:8188')
    p.add_argument('--ckpt', default=None, help='single-file checkpoint the LoRA was made for (SD1.5, SDXL)')
    p.add_argument('--unet', default=None, help='or split files: diffusion model in models/diffusion_models')
    p.add_argument('--clip', default=None)
    p.add_argument('--clip_type', default=None, help='e.g. krea2, flux, wan, qwen_image')
    p.add_argument('--vae', default=None)
    p.add_argument('--sampler', default='euler')
    p.add_argument('--scheduler', default='normal')
    p.add_argument('--lora', action='append', required=True, help='LoRA file in models/loras (repeatable)')
    p.add_argument('--prompts', required=True, help='text file, one prompt per line')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--lora_strength', type=float, default=1.0)
    p.add_argument('--size', type=int, default=1024)
    p.add_argument('--gen_steps', type=int, default=30)
    p.add_argument('--cfg', type=float, default=7.0)
    p.add_argument('--steps', type=int, default=600, help='GCMP training steps')
    p.add_argument('--lr', type=float, default=1e-4)
    a = p.parse_args()

    comfy, cdir = Comfy(a.url), Path(a.comfy_dir)
    if not (a.ckpt or a.unet):
        p.error('give --ckpt, or --unet with --clip, --clip_type and --vae')
    model = a.ckpt or {'unet': a.unet, 'clip': a.clip, 'clip_type': a.clip_type, 'vae': a.vae}
    if 'minimax' in str(a.ckpt or a.unet).lower():
        p.error('MiniMax H3 licenses forbid training other models on H3 outputs, and this converter trains '
                'GCMP on images the LoRA generates. Train GCMP on your own images instead.')
    prompts = [ln.strip() for ln in Path(a.prompts).read_text().splitlines() if ln.strip() and not ln.startswith('#')]
    seeds = [int(s) for s in a.seeds.split(',')]
    for lora in a.lora:
        stem = Path(lora).stem
        ds_name = f'gcmp_teacher_{stem}'
        ds = cdir / 'input' / ds_name
        ds.mkdir(parents=True, exist_ok=True)
        print(f'### {lora}: generating {len(prompts) * len(seeds)} teaching images', flush=True)
        for i, prompt in enumerate(prompts):
            for seed in seeds:
                name = f'{i:03d}_s{seed}'
                if (ds / f'{name}.png').exists():
                    continue
                wf = generate_workflow(model, prompt, seed=seed, adapter=lora, adapter_type='lora',
                                       strength=a.lora_strength, width=a.size, height=a.size,
                                       steps=a.gen_steps, cfg=a.cfg, sampler=a.sampler, scheduler=a.scheduler,
                                       prefix=f'gcmp_teacher/{stem}/{name}')
                hist, _ = comfy.run(wf)
                img = saved_files(hist)[0]
                shutil.copy(cdir / 'output' / img.get('subfolder', '') / img['filename'], ds / f'{name}.png')
                (ds / f'{name}.txt').write_text(prompt)
        print(f'### {lora}: training GCMP ({a.steps} steps)', flush=True)
        prefix = f'loras/gcmp_from_{stem}'
        _, secs = comfy.run(train_workflow(model, ds_name, algorithm='GCMP', steps=a.steps,
                                           learning_rate=a.lr, prefix=prefix, bypass_mode=True))
        files = sorted((cdir / 'output' / 'loras').glob(f'gcmp_from_{stem}_[0-9]*.safetensors'),
                       key=lambda f: f.stat().st_mtime)
        dst = cdir / 'models' / 'loras' / f'{stem}_gcmp.safetensors'
        shutil.copy(files[-1], dst)
        src_mb = (cdir / 'models' / 'loras' / lora).stat().st_size / 1e6
        print(json.dumps({'lora': lora, 'lora_mb': round(src_mb, 2), 'gcmp': dst.name,
                          'gcmp_mb': round(dst.stat().st_size / 1e6, 2), 'train_seconds': round(secs)}, indent=2))


if __name__ == '__main__':
    main()
