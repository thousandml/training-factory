"""CPU test of the AI Toolkit GCMP extension: tiny SDXL-style UNet and Flux transformer.

Uses a stand-in for the compiled gcmp module (a dense matrix), so it checks the AI Toolkit wiring
(layer choice, forward, gradients, multiplier, merge in/out, save/resume, file key names), not GCMP
itself. Run from anywhere with AI Toolkit's Python:

    AITK=/path/to/ai-toolkit python aitoolkit/test_gcmp_aitk.py
"""
import importlib, os, sys, tempfile
AITK = os.environ.get('AITK', '/root/gcmp_test/ai-toolkit')
mock = tempfile.mkdtemp()
os.makedirs(os.path.join(mock, 'training'))
open(os.path.join(mock, 'training', 'gcmp.py'), 'w').write(
    'def coef_shape(M, L): return (M + 1, L)\n'
    'def gcmp_delta(x, coef, out): return x.to(coef.dtype) @ coef[:out].t()\n')
open(os.path.join(mock, 'training', '_cq_training_license.py'), 'w').write('def require_valid(): pass\n')
os.environ['THOUSANDML_TRAINING_FACTORY'] = mock
sys.path.insert(0, AITK); os.chdir(AITK)
ext = os.path.join(AITK, 'extensions', 'thousandml_gcmp')
if not os.path.exists(ext):
    os.symlink(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thousandml_gcmp'), ext)
import torch
importlib.import_module('extensions.thousandml_gcmp')  # what an AI Toolkit job does first
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.config_modules import NetworkConfig
from diffusers import UNet2DConditionModel, FluxTransformer2DModel
torch.manual_seed(0)

def build(model, **kw):
    cfg = NetworkConfig(type='gcmp', linear=16, linear_alpha=16)
    net = LoRASpecialNetwork(text_encoder=None, unet=model, lora_dim=16, alpha=16, multiplier=1.0,
                             train_unet=True, train_text_encoder=False, network_config=cfg,
                             network_type='gcmp', **kw)
    net.force_to('cpu', torch.float32); net._update_torch_multiplier()
    net.apply_to(None, model, False, True)
    return net

def names(net): return [m.lora_name for m in net.get_all_modules()]

# ---------------- SDXL-like UNet (kohya names, non-peft)
unet = UNet2DConditionModel(block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=32,
    down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D'), up_block_types=('CrossAttnUpBlock2D', 'UpBlock2D'),
    attention_head_dim=8, norm_num_groups=8, sample_size=8)
net = build(unet, is_sdxl=True)
ns = names(net)
assert ns and all('time_emb' not in n and 'time_embedding' not in n and 'conv' not in n for n in ns), ns
assert any('attn1_to_q' in n for n in ns), ns
print('SDXL modules:', len(ns), ns[:3])

x = torch.randn(2, 4, 8, 8); t = torch.tensor([10, 20]); c = torch.randn(2, 5, 32)
with torch.no_grad(): base = unet(x, t, c).sample
for m in net.get_all_modules(): torch.nn.init.normal_(m.gcmp_coef, std=0.02)
net.is_active = True
out = unet(x, t, c).sample
out.pow(2).mean().backward()
g = [m.gcmp_coef.grad for m in net.get_all_modules()]
assert all(gg is not None and gg.abs().sum() > 0 for gg in g), 'missing grads'
assert (out - base).abs().max() > 1e-4
# multiplier 0 = base
net.multiplier = 0.0
with torch.no_grad(): assert torch.allclose(unet(x, t, c).sample, base, atol=1e-5)
net.multiplier = 1.0
# merge_in == active forward
with torch.no_grad():
    active = unet(x, t, c).sample
    net.merge_in(1.0); merged = unet(x, t, c).sample
    assert torch.allclose(active, merged, atol=1e-4), (active - merged).abs().max()
    net.merge_out(1.0); assert torch.allclose(unet(x, t, c).sample, active, atol=1e-4)
net.is_active = False
with torch.no_grad(): assert torch.allclose(unet(x, t, c).sample, base, atol=1e-4)
sd = net.get_state_dict(dtype=torch.float32)
assert sd and all(k.endswith('.gcmp_coef') for k in sd), list(sd)[:5]
print('SDXL keys:', list(sd)[:2])
f = tempfile.mktemp(suffix='.safetensors'); net.save_weights(f, dtype=torch.float32)
net2 = build(UNet2DConditionModel(**unet.config), is_sdxl=True)
extra = net2.load_weights(f)
for a, b in zip(net.get_all_modules(), net2.get_all_modules()):
    assert torch.equal(a.gcmp_coef, b.gcmp_coef), a.lora_name
print('SDXL save/resume OK, extra:', extra)

# ---------------- Flux-like transformer (peft names)
flux = FluxTransformer2DModel(patch_size=1, in_channels=8, num_layers=1, num_single_layers=1,
    attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16, pooled_projection_dim=16,
    axes_dims_rope=(2, 2, 4))
net = build(flux, is_flux=True, transformer_only=True)
ns = [n.replace('$$', '.') for n in names(net)]
assert not [n for n in ns if 'norm' in n or 'embed' in n], ns
assert any('transformer_blocks.0.attn.to_q' in n for n in ns), ns
print('Flux modules:', len(ns), ns[:3])
for m in net.get_all_modules(): torch.nn.init.normal_(m.gcmp_coef, std=0.02)
sd = net.get_state_dict(dtype=torch.float32)
print('Flux keys:', list(sd)[:2])
assert all(k.endswith('.gcmp_coef') and '$$' not in k for k in sd)
f = tempfile.mktemp(suffix='.safetensors'); net.save_weights(f, dtype=torch.float32)
net2 = build(FluxTransformer2DModel(**flux.config), is_flux=True, transformer_only=True)
extra = net2.load_weights(f)
for a, b in zip(net.get_all_modules(), net2.get_all_modules()):
    assert torch.equal(a.gcmp_coef, b.gcmp_coef), a.lora_name
print('Flux save/resume OK, extra:', extra)

# ---------------- LoRA still untouched
cfg = NetworkConfig(type='lora', linear=4, linear_alpha=4)
lnet = LoRASpecialNetwork(text_encoder=None, unet=UNet2DConditionModel(**unet.config), lora_dim=4, alpha=4,
                          train_unet=True, train_text_encoder=False, network_config=cfg, network_type='lora', is_sdxl=True)
assert type(lnet.get_all_modules()[0]).__name__ == 'LoRAModule'
print('LoRA path unchanged OK')
print('ALL OK')
