"""GCMP adapters for MOSS-Image (DiffSynth-Studio pipeline).

Shared by train_moss_image.py and generate_moss_image.py. GCMP wraps the same
linear layers DiffSynth's default LoRA uses on MOSS-Image: every projection in
the 42 DiT blocks (q, k, v, o, ffn_up_gate, ffn_down) and in the two text
refiner blocks (qkv, proj, ffn_gate, ffn_up, ffn_down). LoRA baselines are
pointed at the same layers so the comparison is fair.
"""
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import torch



def _pick_attention_backend():
    """DiffSynth picks xformers when it is installed, but xformers' attention needs the
    separate `mslk` package; without it every attention call fails. Fall back to torch
    SDPA (which uses the flash kernels) unless flash-attn or a working xformers exists.
    Must run before diffsynth is imported."""
    if os.environ.get('DIFFSYNTH_ATTENTION_IMPLEMENTATION'):
        return
    if importlib.util.find_spec('flash_attn') or importlib.util.find_spec('flash_attn_interface'):
        return
    try:
        import xformers.ops as xops
        xops.memory_efficient_attention  # raises when mslk is missing
    except Exception:
        os.environ['DIFFSYNTH_ATTENTION_IMPLEMENTATION'] = 'torch'


_pick_attention_backend()

# gcmp, cq_linear and the license module are the compiled files in training/.
TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

# Leaf names of the projections to adapt.
BLOCK_LEAVES = ('q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down')
TEXT_LEAVES = ('qkv', 'proj', 'ffn_gate', 'ffn_up', 'ffn_down')
TARGETS = tuple(sorted(set(BLOCK_LEAVES + TEXT_LEAVES)))
SCOPES = {
    'all': ('layers.', 'text_embedder.blocks.'),   # same layers as DiffSynth's default LoRA
    'blocks': ('layers.',),                        # DiT blocks only
}

# Hugging Face and ModelScope use different repository names.
HF_IDS = {'openmoss/MOSS-Image-Base': 'OpenMOSS-Team/MOSS-Image-Base',
          'openmoss/MOSS-Image-SFT': 'OpenMOSS-Team/MOSS-Image-SFT'}


def model_id_for_source(model_id):
    src = os.environ.get('DIFFSYNTH_DOWNLOAD_SOURCE', 'modelscope').lower()
    return HF_IDS.get(model_id, model_id) if src == 'huggingface' else model_id


def model_configs(model_id):
    from diffsynth.core import ModelConfig
    mid = model_id_for_source(model_id)
    return [
        ModelConfig(model_id=mid, origin_file_pattern='transformer/diffusion_pytorch_model*.safetensors'),
        ModelConfig(model_id=mid, origin_file_pattern='text_encoder/model*.safetensors'),
        ModelConfig(model_id=mid, origin_file_pattern='vae/diffusion_pytorch_model.safetensors',
                    computation_dtype=torch.float32),
    ]


def tokenizer_config(model_id):
    from diffsynth.core import ModelConfig
    return ModelConfig(model_id=model_id_for_source(model_id), origin_file_pattern='tokenizer/')


def lora_target_names(dit, scope='all'):
    """Full module names for a LoRA baseline on exactly the GCMP layers."""
    prefixes = SCOPES[scope]
    return [name for name, m in dit.named_modules()
            if isinstance(m, torch.nn.Linear) and name.split('.')[-1] in TARGETS and name.startswith(prefixes)]


def _load_kernels(kernel_module='cq.cq_kernels'):
    try:
        importlib.import_module(kernel_module)
    except ImportError as exc:
        print(f'GCMP: {kernel_module} not importable ({exc}); using the torch implementation')


def attach_gcmp(dit, scale=1.0, scope='all', kernel_module='cq.cq_kernels'):
    """Freeze the DiT and wrap the target projections with GCMP. Returns the module names."""
    from _cq_training_license import require_valid
    require_valid()
    _load_kernels(kernel_module)
    import gcmp
    prefixes = SCOPES[scope]
    dit.requires_grad_(False)
    wrapped = gcmp.inject_gcmp(dit, TARGETS, scale=scale, allow_dense=True,
                               include=lambda name: name.startswith(prefixes))
    print(gcmp.trainable_summary(dit))
    return wrapped


def save_gcmp(dit, output_dir, base_model, dtype='bf16'):
    """Save in the GCMP adapter format. Older gcmp builds have no dtype argument and
    always write fp32; in that case the file is converted afterwards."""
    import gcmp
    want = {'bf16': torch.bfloat16, 'fp32': torch.float32}[dtype]
    try:
        return gcmp.save_adapter(dit, output_dir, base_model, dtype=want)
    except TypeError as exc:
        if 'dtype' not in str(exc):
            raise
    out = Path(gcmp.save_adapter(dit, output_dir, base_model) or output_dir)
    if want != torch.float32:
        _cast_safetensors(out / 'adapter_model.safetensors', want)
    return out


def _cast_safetensors(path, dtype):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    with safe_open(str(path), framework='pt') as f:
        meta = f.metadata()
    tensors = {k: v.to(dtype).contiguous() for k, v in load_file(str(path)).items()}
    save_file(tensors, str(path), metadata=meta)


def _adapter_scope(adapter_dir):
    import json
    cfg = json.loads((Path(adapter_dir) / 'adapter_config.json').read_text())
    return cfg, ('all' if any(n.startswith('text_embedder.') for n in cfg['modules']) else 'blocks')


def _coefs(module):
    return [p for n, p in module.named_parameters() if n.endswith('gcmp_coef')]


def load_gcmp(dit, adapter_dir, strength=1.0):
    """Attach GCMP with the adapter's own scale and scope, then load its coefficients.
    strength scales the adapter's effect (the update is linear in its coefficients)."""
    import gcmp
    cfg, scope = _adapter_scope(adapter_dir)
    attach_gcmp(dit, scale=float(cfg.get('scale', 1.0)), scope=scope)
    out = gcmp.load_adapter(dit, adapter_dir)
    if strength != 1.0:
        with torch.no_grad():
            for p in _coefs(dit):
                p.mul_(strength)
    return out


# ----------------------------------------------------------------------------- merging
# A GCMP layer computes base(x) + delta(x), and delta is linear in x. Probing it with
# identity rows gives the dense weight change, which can be added to the base weight.
# After merging, the model is a plain MOSS-Image DiT: same speed and memory as the base.

class _ZeroBase:
    """Temporarily replace a base Linear's weight and bias with zeros (in `dtype`), so the
    wrapped layer returns only its adapter delta. Restores the original tensors on exit."""
    def __init__(self, base, dtype):
        self.base, self.dtype = base, dtype

    def __enter__(self):
        b = self.base
        self.w, self.bias = b.weight.data, (b.bias.data if b.bias is not None else None)
        b.weight.data = torch.zeros(self.w.shape, device=self.w.device, dtype=self.dtype)
        if self.bias is not None:
            b.bias.data = torch.zeros(self.bias.shape, device=self.bias.device, dtype=self.dtype)
        return self

    def __exit__(self, *exc):
        self.base.weight.data = self.w
        if self.bias is not None:
            self.base.bias.data = self.bias


def _delta_fn(module, base):
    """Return f(x) -> adapter delta for x[n, in], computed in fp32 when the kernels allow it."""
    dev = base.weight.device

    def run(x, dtype):
        with _ZeroBase(base, dtype):
            return module(x.to(dtype)).float()

    probe = torch.zeros(2, base.in_features, device=dev)
    try:
        run(probe, torch.float32)
        return lambda x: run(x, torch.float32)
    except RuntimeError:  # kernels without fp32 support: use the model dtype
        dt = base.weight.dtype
        return lambda x: run(x, dt)


@torch.no_grad()
def delta_weight(module, base, chunk=2048):
    """Dense fp32 weight change [out, in] that a GCMP-wrapped Linear adds to `base`."""
    f = _delta_fn(module, base)
    n, dev = base.in_features, base.weight.device
    D = torch.empty(base.out_features, n, device=dev, dtype=torch.float32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        eye = torch.zeros(e - s, n, device=dev)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        D[:, s:e] = f(eye).t()
    return D


def _set_module(root, name, module):
    parent_name, _, attr = name.rpartition('.')
    setattr(root.get_submodule(parent_name) if parent_name else root, attr, module)


@torch.no_grad()
def merge_gcmp(dit, adapter_dir, strength=1.0):
    """Fold a GCMP adapter into the DiT weights and remove the wrappers.

    Stacks: call again with another adapter. Undo: call again with -strength (small bf16
    rounding), or reload the base weights. Returns the number of merged layers."""
    import time
    t0 = time.time()
    cfg, scope = _adapter_scope(adapter_dir)
    bases = {n: dit.get_submodule(n) for n in lora_target_names(dit, scope)}
    load_gcmp(dit, adapter_dir, strength=strength)
    for name, base in bases.items():
        wrapped = dit.get_submodule(name)
        D = delta_weight(wrapped, base)
        base.weight.copy_((base.weight.float() + D).to(base.weight.dtype))
        _set_module(dit, name, base)
        del D
    dit.requires_grad_(False)
    print(f'GCMP: merged {len(bases)} layers from {adapter_dir} (strength {strength}) in {time.time() - t0:.1f}s')
    return len(bases)


def file_size_mb(path):
    p = Path(path)
    files = [p] if p.is_file() else [f for f in p.rglob('*') if f.is_file()]
    return sum(f.stat().st_size for f in files) / 1e6
