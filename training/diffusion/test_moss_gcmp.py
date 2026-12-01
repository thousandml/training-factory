#!/usr/bin/env python3
"""CPU check that GCMP attaches, trains, saves and reloads on the MOSS-Image DiT.

Uses a tiny random MOSS-Image DiT, so no model download or GPU is needed:
  python training/diffusion/test_moss_gcmp.py
"""
import os, sys, tempfile
from pathlib import Path
# CPU test: GPU-only attention backends (xformers, flash-attn) can't run here.
os.environ.setdefault('DIFFSYNTH_ATTENTION_IMPLEMENTATION', 'torch')
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import moss_gcmp
from diffsynth.models.moss_image_dit import MOSSImageDiT

def tiny():
    torch.manual_seed(0)
    return MOSSImageDiT(dim=64, ffn_dim=128, num_heads=4, num_layers=3, text_dim=32, freq_dim=16, latent_channels=8)

def run(dit, ckpt=False):
    torch.manual_seed(1)
    x = torch.randn(2, 8, 4, 4); ctx = torch.randn(2, 5, 32); mask = torch.ones(2, 5, dtype=torch.bool); mask[1, 3:] = 0
    return dit(hidden_states=x, timestep=torch.tensor([500.0]), encoder_hidden_states=ctx,
               encoder_attention_mask=mask, use_gradient_checkpointing=ckpt)

# 1. GCMP attaches to exactly the expected layers and starts as a no-op
dit = tiny(); ref = run(dit).detach()
names = moss_gcmp.attach_gcmp(dit, scope='all')
exp = 3 * 6 + 2 * 5
assert len(names) == exp, (len(names), exp)
assert all(n.startswith(('layers.', 'text_embedder.blocks.')) for n in names)
assert torch.allclose(run(dit), ref, atol=1e-6), 'zero-init GCMP must not change outputs'
trainable = [n for n, p in dit.named_parameters() if p.requires_grad]
assert trainable and all(n.endswith('gcmp_coef') for n in trainable)
print('attach ok:', len(names), 'layers,', sum(p.numel() for p in dit.parameters() if p.requires_grad), 'trainable params')

# 2. gradients flow with DiffSynth's gradient checkpointing, and a few steps move the output
opt = torch.optim.AdamW([p for p in dit.parameters() if p.requires_grad], lr=1e-2)
target = torch.randn_like(ref)
losses = []
for _ in range(5):
    loss = torch.nn.functional.mse_loss(run(dit, ckpt=True), target); opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
assert losses[-1] < losses[0], losses
print('train ok:', [round(l, 4) for l in losses])

# 3. save -> load into a fresh DiT reproduces outputs exactly
out = run(dit).detach()
with tempfile.TemporaryDirectory() as d:
    moss_gcmp.save_gcmp(dit, d, 'tiny')
    from safetensors.torch import load_file
    assert all(t.dtype == torch.bfloat16 for t in load_file(f'{d}/adapter_model.safetensors').values())
    dit2 = tiny(); moss_gcmp.load_gcmp(dit2, d)
    assert torch.allclose(run(dit2), out, atol=1e-3, rtol=1e-2)  # bf16 storage
    print('save/load ok, adapter size', round(moss_gcmp.file_size_mb(d), 3), 'MB')

# 4. blocks-only scope
dit3 = tiny(); n3 = moss_gcmp.attach_gcmp(dit3, scope='blocks'); assert len(n3) == 18 and all(n.startswith('layers.') for n in n3)
# 5. LoRA baseline targets the same layers
lt = moss_gcmp.lora_target_names(tiny(), 'all'); assert sorted(lt) == sorted(names), (len(lt), len(names))
from peft import LoraConfig, inject_adapter_in_model
m = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=lt), tiny())
assert sum('lora_A' in n for n, _ in m.named_parameters()) == exp
print('lora targets ok:', len(lt))

# 6. merging into the weights gives the same model as separate layers, with plain Linear layers left
rel = lambda a, b: float((a.detach() - b.detach()).norm() / b.detach().norm())
base_out = run(tiny()).detach()
with tempfile.TemporaryDirectory() as d:
    moss_gcmp.save_gcmp(dit, d, 'tiny')
    layers = tiny(); moss_gcmp.load_gcmp(layers, d); want = run(layers).detach()
    merged = tiny(); n = moss_gcmp.merge_gcmp(merged, d); got = run(merged).detach()
    assert n == exp and not list(merged.parameters())[0].requires_grad
    assert not any(n.endswith('gcmp_coef') for n, _ in merged.named_parameters()), 'adapter layers must be gone after merge'
    assert rel(got, want) < 1e-3, rel(got, want)
    print('merge ok: merged vs separate layers rel diff', f'{rel(got, want):.1e}')
    # 7. strength: 0.5 merged == 0.5 as layers, and undo returns to the base model
    h1 = tiny(); moss_gcmp.load_gcmp(h1, d, strength=0.5)
    h2 = tiny(); moss_gcmp.merge_gcmp(h2, d, strength=0.5)
    assert rel(run(h2), run(h1)) < 1e-3
    moss_gcmp.merge_gcmp(merged, d, strength=-1.0)
    assert rel(run(merged), base_out) < 1e-3, rel(run(merged), base_out)
    print('strength and undo ok')
print('ALL OK')
