#!/usr/bin/env python3
"""Check the GCMP ComfyUI adapter against ComfyUI's own code (no model download needed).

  python comfyui/test_comfy_gcmp.py --comfy_dir /workspace/ComfyUI

Checks: GCMP registers with ComfyUI; a GCMP file loads through comfy.lora; merging (ModelPatcher,
strength 0.7) and bypass mode give the same output as GCMP applied directly; unpatching restores
the base weights; weight-mode and bypass-mode training give the same gradients; the Train LoRA
node's own setup creates GCMP layers; save -> reload -> resume keeps the trained values.
Runs on the GPU when there is one (native kernels), otherwise on the CPU.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--comfy_dir', required=True)
a = p.parse_args()
use_cpu = not __import__('torch').cuda.is_available()
sys.argv = ['main.py'] + (['--cpu'] if use_cpu else [])
os.chdir(a.comfy_dir)
sys.path.insert(0, a.comfy_dir)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.lora  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.utils  # noqa: E402
import comfy.weight_adapter as wa  # noqa: E402
import safetensors.torch as st  # noqa: E402
# Load the trainer the way the ComfyUI server does (by file path, module name = the path), so we
# check that GCMP patches the copy the server actually uses.
import importlib.util  # noqa: E402
_tp = os.path.join(a.comfy_dir, 'comfy_extras', 'nodes_train.py')
_spec = importlib.util.spec_from_file_location(os.path.splitext(_tp)[0], _tp)
server_trainer = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = server_trainer
_spec.loader.exec_module(server_trainer)
import comfyui.nodes  # noqa: E402,F401  (registers GCMP)
from comfyui import gcmp_comfy as gc  # noqa: E402
_setup_lora_adapters = server_trainer._setup_lora_adapters  # the server's (patched) trainer
_setup_lora_adapters_bypass = server_trainer._setup_lora_adapters_bypass

dev = torch.device('cpu' if use_cpu else 'cuda')
rel = lambda x, y: float((x.detach().float() - y.detach().float()).norm() / y.detach().float().norm())  # noqa: E731
ok = True


def check(name, cond, info=''):
    global ok
    ok &= bool(cond)
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


check('GCMP registered', 'GCMP' in wa.adapter_maps and gc.GCMPAdapter in wa.adapters)
check("Train LoRA node patched in the copy ComfyUI's server loads", getattr(server_trainer, '_gcmp_patched', False))
gc.gcmp_module()
torch.manual_seed(0)
O, I = 320, 640
W = torch.randn(O, I, device=dev) * 0.05
x = torch.randn(7, I, device=dev)
tr = gc.GCMPAdapter.create_train(W)
tr.gcmp_coef.data.normal_(0, 0.02)
coef = tr.gcmp_coef.detach().clone()
d_ref = gc.delta(x, coef, O)
check('adapter changes the output', rel(d_ref, x @ W.t()) > 1e-3, f'(relative size {rel(d_ref, x @ W.t()):.3f})')

key = 'diffusion_model.blocks.0.lin'
pd = comfy.lora.load_lora({f'{key}.gcmp_coef': coef.cpu()}, {key: f'{key}.weight'})
ad = pd.get(f'{key}.weight')
check('loads through comfy.lora', isinstance(ad, gc.GCMPAdapter))


class Blk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = comfy.ops.disable_weight_init.Linear(I, O)
        self.conv = comfy.ops.disable_weight_init.Conv2d(3, 4, 3)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = torch.nn.Module()
        self.diffusion_model.blocks = torch.nn.ModuleList([Blk()])
        self.diffusion_model.time_embed = comfy.ops.disable_weight_init.Linear(16, 32)  # global layer


net = Net().to(dev)
with torch.no_grad():
    net.diffusion_model.blocks[0].lin.weight.copy_(W)
    net.diffusion_model.blocks[0].lin.bias.zero_()
mp = comfy.model_patcher.ModelPatcher(net, dev, dev)
mp.add_patches(pd, 0.7)
mp.patch_model()
r = rel(net.diffusion_model.blocks[0].lin(x), x @ W.t() + 0.7 * d_ref)
check('merged by ModelPatcher (strength 0.7)', r < 1e-3, f'(rel diff {r:.1e})')
mp.unpatch_model()
del mp
check('unpatch restores the base weights', rel(net.diffusion_model.blocks[0].lin.weight, W) < 1e-6)
r = rel(ad.h(x, x @ W.t()), d_ref)
check('bypass mode', r < 1e-3, f'(rel diff {r:.1e})')

t1, t2 = gc.GCMPDiff(coef.clone()), gc.GCMPDiff(coef.clone())
tgt = torch.randn(7, O, device=dev)
F.mse_loss(F.linear(x, t1(W)), tgt).backward()
F.mse_loss(F.linear(x, W) + t2.h(x, F.linear(x, W)), tgt).backward()
r = rel(t1.gcmp_coef.grad, t2.gcmp_coef.grad)
check('training gradients: weight mode == bypass mode', r < 1e-3, f'(rel diff {r:.1e})')


class MockPatcher:
    def __init__(self, model):
        self.model, self.wrappers = model, {}

    def add_weight_wrapper(self, k, adapter):
        self.wrappers[k] = adapter


for bypass in (False, True):
    setup = _setup_lora_adapters_bypass if bypass else _setup_lora_adapters
    lsd = setup(MockPatcher(Net().to(dev)), {}, 'GCMP', torch.float32, 8)[0]
    check(f'Train LoRA node setup ({"bypass" if bypass else "normal"} mode): GCMP only on block projections',
          sorted(lsd) == [f'{key}.gcmp_coef'], str(sorted(lsd)))
    lora_sd = setup(MockPatcher(Net().to(dev)), {}, 'LoRA', torch.float32, 8)[0]
    check('LoRA keeps ComfyUI defaults (all layers, biases)',
          any('time_embed' in k for k in lora_sd) and any(k.endswith('.diff_b') for k in lora_sd))

lsd[f'{key}.gcmp_coef'].data.copy_(coef)
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, 'a.safetensors')
    st.save_file({k: v.detach().cpu().contiguous() for k, v in lsd.items()}, f)
    lsd2 = _setup_lora_adapters(MockPatcher(Net().to(dev)), comfy.utils.load_torch_file(f), 'GCMP', torch.float32, 8)[0]
    resumed = lsd2[f'{key}.gcmp_coef']
    check('save -> reload -> resume', rel(resumed.cpu(), coef.cpu()) < 1e-6)
    t3 = gc.GCMPDiff(resumed.detach().cpu().clone())  # resumed adapters come back on the CPU
    r = rel(t3.h(x, x @ W.t()), d_ref)
    check('resumed adapter works on the model device', r < 1e-3, f'(rel diff {r:.1e})')

print('ALL OK' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
