#!/usr/bin/env python3
"""GCMP vs LoRA inside ComfyUI, through ComfyUI's own nodes (needs a running ComfyUI server).

Trains each adapter with the built-in Train LoRA node on the same photos, saves it with Save LoRA
Weights, then generates the same prompts and seeds with the base model, each LoRA (LoraLoaderModelOnly)
and GCMP (Load GCMP Adapter, merged). Writes images, timings, file sizes and a grid to --out.

Normally started by run_comfyui_test.sh, which installs ComfyUI, the model and the dataset.
"""
import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflows import generate_workflow, train_workflow  # noqa: E402


class Comfy:
    def __init__(self, url):
        self.url = url.rstrip('/')

    def _req(self, path, data=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(data).encode() if data else None,
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def run(self, wf, timeout=6 * 3600):
        try:
            pid = self._req('/prompt', {'prompt': wf, 'client_id': 'gcmp-test'})['prompt_id']
        except urllib.error.HTTPError as e:
            raise RuntimeError(f'ComfyUI rejected the workflow: {e.read().decode()[:2000]}') from None
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                h = self._req(f'/history/{pid}')
            except urllib.error.URLError:
                raise SystemExit('ComfyUI stopped responding (the server process died, usually out of CPU RAM '
                                 'or a crash). See comfyui.log in the output folder, and dmesg | tail.') from None
            if pid in h:
                st = h[pid].get('status', {})
                if st.get('status_str') != 'success':
                    msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
                    raise RuntimeError(f'workflow failed: {json.dumps(msgs)[:3000]}')
                return h[pid], time.time() - t0
            time.sleep(1.0)
        raise TimeoutError('workflow did not finish')


def count_params(path):
    """(adapter parameters, all parameters) in a saved file. Adapter = GCMP coefficients or LoRA
    up/down matrices; the rest are the bias/norm offsets ComfyUI's trainer also learns."""
    import math
    from safetensors import safe_open
    adapter_suffixes = ('.gcmp_coef', '.lora_up.weight', '.lora_down.weight', '.lora_A.weight', '.lora_B.weight')
    n_adapter = n_all = 0
    with safe_open(str(path), 'pt') as f:
        for k in f.keys():
            n = math.prod(f.get_slice(k).get_shape())
            n_all += n
            n_adapter += n if k.endswith(adapter_suffixes) else 0
    return n_adapter, n_all


def saved_files(hist, kind='images'):
    out = []
    for node in hist.get('outputs', {}).values():
        for item in node.get(kind, []):
            out.append(item)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--comfy_dir', required=True)
    p.add_argument('--url', default='http://127.0.0.1:8188')
    p.add_argument('--ckpt', default='sd_xl_base_1.0.safetensors', help='single-file checkpoint (SD1.5, SDXL)')
    p.add_argument('--unet', default=None, help='split files instead of --ckpt: diffusion model used for training')
    p.add_argument('--gen_unet', default=None, help='diffusion model used for generation (default: --unet), '
                   'e.g. train on Krea 2 RAW and generate with Krea 2 Turbo')
    p.add_argument('--clip', default=None)
    p.add_argument('--clip_type', default=None)
    p.add_argument('--vae', default=None)
    p.add_argument('--weight_dtype', default='default')
    p.add_argument('--conditioning', default=None, help='minimax_h3_image for MiniMax H3 Image')
    p.add_argument('--latent_node', default=None, help='e.g. EmptyFlux2LatentImage (MOSS-Image)')
    p.add_argument('--sampler', default='euler')
    p.add_argument('--scheduler', default='normal')
    p.add_argument('--lora_bypass', action='store_true', help='train LoRA in bypass mode too (quantized models)')
    p.add_argument('--offloading', action='store_true', help='offload weights to CPU while training (less VRAM)')
    p.add_argument('--checkpoint_depth', type=int, default=2)
    p.add_argument('--dataset', default='gcmp_dog', help='folder in ComfyUI/input')
    p.add_argument('--prompts', required=True)
    p.add_argument('--seeds', default='0,1')
    p.add_argument('--cases', default='gcmp,lora16,lora32')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--gcmp_lr', type=float, default=5e-5)
    p.add_argument('--lora_lr', type=float, default=5e-4, help="ComfyUI's default for LoRA")
    p.add_argument('--gen_steps', type=int, default=30)
    p.add_argument('--cfg', type=float, default=7.0)
    p.add_argument('--size', type=int, default=1024)
    p.add_argument('--tag', default='sdxl')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    comfy, cdir, out = Comfy(a.url), Path(a.comfy_dir), Path(a.out)
    if a.unet:
        split = {'clip': a.clip, 'clip_type': a.clip_type, 'vae': a.vae, 'weight_dtype': a.weight_dtype}
        if a.conditioning:
            split['conditioning'] = a.conditioning
        if a.latent_node:
            split['latent_node'] = a.latent_node
        train_model, gen_model = dict(split, unet=a.unet), dict(split, unet=a.gen_unet or a.unet)
    else:
        train_model = gen_model = a.ckpt
    out.mkdir(parents=True, exist_ok=True)
    prompts = [ln.strip() for ln in Path(a.prompts).read_text().splitlines() if ln.strip() and not ln.startswith('#')]
    seeds = [int(s) for s in a.seeds.split(',')]
    # a case is gcmp, lora16, lora32, ... optionally with its own learning rate: gcmp@5e-5
    specs = []
    for c in (c.strip() for c in a.cases.split(',') if c.strip()):
        kind, _, lr = c.partition('@')
        specs.append((c.replace('@', '_lr'), kind, float(lr) if lr else None))
    cases = [n for n, _, _ in specs]
    spec_of = {n: (k, lr) for n, k, lr in specs}
    summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}

    # 1. train each adapter inside ComfyUI
    for case in cases:
        name = f'{a.tag}_{case}.safetensors'
        dst = cdir / 'models' / 'loras' / name
        if dst.exists() and case in summary:
            print(f'### {case}: already trained')
            continue
        kind, lr_override = spec_of[case]
        algo, rank, lr = ('GCMP', 16, a.gcmp_lr) if kind == 'gcmp' else ('LoRA', int(kind[4:]), a.lora_lr)
        lr = lr_override or lr
        prefix = f'loras/gcmp_test_{a.tag}_{case}'
        print(f'### training {case}: {algo} rank={rank} lr={lr} steps={a.steps}', flush=True)
        wf = train_workflow(train_model, a.dataset, algorithm=algo, steps=a.steps, learning_rate=lr, rank=rank,
                            prefix=prefix, bypass_mode=(algo == 'GCMP' or a.lora_bypass), offloading=a.offloading,
                            checkpoint_depth=a.checkpoint_depth)
        _, secs = comfy.run(wf)
        files = sorted((cdir / 'output' / 'loras').glob(f'gcmp_test_{a.tag}_{case}_[0-9]*.safetensors'),
                       key=lambda f: f.stat().st_mtime)
        if not files:
            raise SystemExit(f'no saved adapter for {case} in {cdir}/output/loras')
        shutil.copy(files[-1], dst)
        n_adapter, n_all = count_params(dst)
        summary[case] = {'algorithm': algo, 'rank': rank if algo == 'LoRA' else None, 'learning_rate': lr,
                         'bypass_mode': algo == 'GCMP' or a.lora_bypass,
                         'train_model': train_model, 'gen_model': gen_model,
                         'steps': a.steps, 'train_seconds': round(secs, 1),
                         'seconds_per_step': round(secs / a.steps, 3),
                         'file_mb': round(dst.stat().st_size / 1e6, 2),
                         'adapter_params': n_adapter, 'all_params_in_file': n_all, 'file': name}
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary[case], indent=2), flush=True)

    # 2. generate the same prompts and seeds with base and each adapter
    for case in ['base'] + cases:
        folder = out / case
        if (folder / 'timing.json').exists():
            print(f'### {case}: already generated')
            continue
        folder.mkdir(parents=True, exist_ok=True)
        adapter = None if case == 'base' else summary[case]['file']
        kind = 'gcmp' if case.startswith('gcmp') else 'lora'
        times = []
        for i, prompt in enumerate(prompts):
            for seed in seeds:
                wf = generate_workflow(gen_model, prompt, seed=seed, adapter=adapter, adapter_type=kind,
                                       width=a.size, height=a.size, steps=a.gen_steps, cfg=a.cfg,
                                       sampler=a.sampler, scheduler=a.scheduler,
                                       prefix=f'gcmp_test/{a.tag}/{case}/p{i:03d}_s{seed}')
                hist, secs = comfy.run(wf)
                times.append(secs)
                img = saved_files(hist)[0]
                src = cdir / 'output' / img.get('subfolder', '') / img['filename']
                shutil.copy(src, folder / f'p{i:03d}_s{seed}.png')
                print(f'  {case} p{i} s{seed}: {secs:.1f}s', flush=True)
        info = {'first_image_seconds': round(times[0], 2),  # includes loading the adapter (and merging)
                'seconds_per_image': round(sum(times[1:]) / max(len(times) - 1, 1), 2),
                'images': len(times)}
        if adapter:
            info['size_mb'] = summary[case]['file_mb']
        (folder / 'timing.json').write_text(json.dumps(info, indent=2))
        (folder / 'prompts.json').write_text(json.dumps(prompts, indent=2))
        summary.setdefault('generation', {})[case] = info
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))

    # 3. table
    rows = ['| Adapter | Algorithm | LR | File (MB) | Adapter params | Train s/step | '
            'Generation s/image | First image incl. load (s) |', '|---|---|---:|---:|---:|---:|---:|---:|']
    gen = summary.get('generation', {})
    rows.append(f"| base | – | – | – | – | – | {gen.get('base', {}).get('seconds_per_image', '-')} | "
                f"{gen.get('base', {}).get('first_image_seconds', '-')} |")
    for c in cases:
        s = summary[c]
        rows.append(f"| {c} | {s['algorithm']}{' r=' + str(s['rank']) if s['rank'] else ''} | {s['learning_rate']} | "
                    f"{s['file_mb']} | {s['adapter_params']:,} | {s['seconds_per_step']} | "
                    f"{gen.get(c, {}).get('seconds_per_image', '-')} | {gen.get(c, {}).get('first_image_seconds', '-')} |")
    (out / 'summary.md').write_text('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    main()
