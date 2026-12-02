"""GCMP as a ComfyUI weight adapter.

Registering the adapter makes GCMP work everywhere ComfyUI handles LoRA-style files, on any
model ComfyUI supports (SD1.5, SDXL, Flux, Wan, Qwen-Image, HunyuanVideo, ...):

  * Loading: the standard "Load LoRA" / "LoraLoaderModelOnly" nodes (and LoRA stacks) load
    GCMP .safetensors files. By default ComfyUI merges the adapter into the weights when the
    model is loaded, so generation runs at base speed with no extra VRAM, and the strength
    slider works. Bypass mode (no weight changes, for quantized or offloaded models) is also
    supported.
  * Training: the built-in "Train LoRA" node gets "GCMP" in its algorithm list. Normal mode
    and bypass mode both work. "Save LoRA Weights" writes a GCMP file that loads as above.

File format: a plain .safetensors file with one tensor per adapted layer, named
"<comfy weight key without .weight>.gcmp_coef" (for example
"diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.gcmp_coef"), optionally
"<...>.gcmp_scale". GCMP adapts 2-D (linear) weights; other layers are left unchanged.
"""
import logging
import os
import sys
from typing import Optional

import torch

import comfy.model_management
import comfy.weight_adapter as weight_adapter
from comfy.weight_adapter.base import WeightAdapterBase, WeightAdapterTrainBase

log = logging.getLogger('GCMP')

# The compiled GCMP files (gcmp, the license module, optional cq kernels) live in training/.
_TRAINING_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training')
_GCMP = None
_GCMP_ERROR = None
CHUNK = 1024  # identity rows per probe when materialising a dense weight change


def _lfs_pointers():
    """Names of compiled files that are still Git LFS pointer text (cloned without git-lfs)."""
    found = []
    try:
        names = os.listdir(_TRAINING_DIR)
    except OSError:
        return found
    for name in names:
        if not name.endswith(('.so', '.pyd')):
            continue
        path = os.path.join(_TRAINING_DIR, name)
        try:
            if os.path.getsize(path) < 1024:
                with open(path, 'rb') as f:
                    if f.read(40).startswith(b'version https://git-lfs'):
                        found.append(name)
        except OSError:
            pass
    return sorted(found)


def gcmp_module():
    """Import the compiled GCMP module once (license check included)."""
    global _GCMP, _GCMP_ERROR
    if _GCMP is not None:
        return _GCMP
    if _GCMP_ERROR is not None:
        raise RuntimeError(_GCMP_ERROR)
    if _TRAINING_DIR not in sys.path:
        sys.path.insert(0, _TRAINING_DIR)
    pointers = _lfs_pointers()
    if pointers:
        _GCMP_ERROR = ('GCMP is not available: the compiled files in ' + _TRAINING_DIR + ' are Git LFS '
                       'placeholders, not the real files (' + ', '.join(pointers) + '). Update the '
                       'node pack (git pull), or run "git lfs install && git lfs pull" inside it.')
        log.error(_GCMP_ERROR)
        raise RuntimeError(_GCMP_ERROR)
    try:
        from _cq_training_license import require_valid
        require_valid()
        try:  # native kernels are optional; without them GCMP uses its torch implementation
            import cq.cq_kernels  # noqa: F401
        except Exception as exc:
            log.info('GCMP: native kernels not loaded (%s); using the torch implementation', exc)
        import gcmp
        for name in ('gcmp_delta', 'coef_shape'):
            if not hasattr(gcmp, name):
                raise ImportError(f'this gcmp build has no {name}(); update training-factory')
    except Exception as exc:
        py = f'{sys.version_info.major}.{sys.version_info.minor}'
        _GCMP_ERROR = (f'GCMP is not available: {exc}. The compiled GCMP files in {_TRAINING_DIR} must '
                       f'match this Python ({py}) and platform ({sys.platform}); see comfyui/README.md.')
        raise RuntimeError(_GCMP_ERROR) from exc
    _GCMP = gcmp
    return gcmp


def coef_shape(out_features, in_features):
    return tuple(int(v) for v in gcmp_module().coef_shape(int(out_features), int(in_features)))


def delta(x, coef, out_features):
    """GCMP weight change applied to x[..., in] -> fp32 [..., out]."""
    lead, flat = x.shape[:-1], x.reshape(-1, x.shape[-1])
    try:
        y = gcmp_module().gcmp_delta(flat, coef, int(out_features))
    except RuntimeError:
        if flat.dtype == torch.bfloat16:  # kernels that only take bf16 inputs; identity rows stay exact
            raise
        y = gcmp_module().gcmp_delta(flat.to(torch.bfloat16), coef, int(out_features))
    return y.float().reshape(*lead, int(out_features))


@torch.no_grad()
def dense_delta(coef, out_features, in_features, device=None, chunk=CHUNK):
    """The adapter's dense weight change [out, in] in fp32, built from identity probes."""
    device = device or coef.device
    coef = coef.to(device=device, dtype=torch.float32)
    D = torch.empty(out_features, in_features, device=device, dtype=torch.float32)
    for s in range(0, in_features, chunk):
        e = min(in_features, s + chunk)
        eye = torch.zeros(e - s, in_features, device=device, dtype=torch.float32)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        D[:, s:e] = delta(eye, coef, out_features).t()
    return D


class _DenseDelta(torch.autograd.Function):
    """Dense weight change with a memory-light backward (recomputes one chunk at a time)."""

    @staticmethod
    def forward(ctx, coef, out_features, in_features, chunk):
        ctx.save_for_backward(coef)
        ctx.dims = (out_features, in_features, chunk)
        return dense_delta(coef, out_features, in_features, chunk=chunk)

    @staticmethod
    def backward(ctx, grad_d):
        (coef,) = ctx.saved_tensors
        out_features, in_features, chunk = ctx.dims
        grad = torch.zeros_like(coef, dtype=torch.float32)
        for s in range(0, in_features, chunk):
            e = min(in_features, s + chunk)
            eye = torch.zeros(e - s, in_features, device=coef.device, dtype=torch.float32)
            eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
            with torch.enable_grad():
                c = coef.detach().float().requires_grad_(True)
                y = delta(eye, c, out_features)
                (g,) = torch.autograd.grad(y, c, grad_d[:, s:e].t().float())
            grad += g
        return grad.to(coef.dtype), None, None, None


class GCMPDiff(WeightAdapterTrainBase):
    """Trainable GCMP layer for ComfyUI's Train LoRA node (normal and bypass mode)."""

    def __init__(self, coef, scale=1.0):
        super().__init__()
        self.gcmp_coef = torch.nn.Parameter(coef)
        self.scale = float(scale)

    def _coef_on(self, device):
        # resumed adapters are loaded on the CPU; .to() keeps the gradient path to the parameter
        c = self.gcmp_coef
        return c if c.device == device else c.to(device)

    def __call__(self, w):
        if w.ndim != 2:
            return w
        D = _DenseDelta.apply(self._coef_on(w.device), w.shape[0], w.shape[1], CHUNK)
        return (w.float() + self.scale * D).to(w.dtype)

    def h(self, x, base_out):
        if not x.is_floating_point() or base_out.shape[-1] == 0:
            return 0
        scale = self.scale * getattr(self, 'multiplier', 1.0)
        return (delta(x, self._coef_on(x.device), base_out.shape[-1]) * scale).to(base_out.dtype)

    def passive_memory_usage(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())


class _NoOpDiff(WeightAdapterTrainBase):
    """Layers GCMP doesn't adapt (convolutions): unchanged, no parameters."""

    def __call__(self, w):
        return w

    def h(self, x, base_out):
        return 0

    def passive_memory_usage(self):
        return 0


class GCMPAdapter(WeightAdapterBase):
    name = 'gcmp'

    def __init__(self, loaded_keys, weights):
        self.loaded_keys = loaded_keys
        self.weights = weights  # (coef, scale)

    @classmethod
    def load(cls, x: str, lora: dict, alpha: float, dora_scale, loaded_keys: set = None) -> Optional['GCMPAdapter']:
        key = f'{x}.gcmp_coef'
        if key not in lora:
            return None
        if loaded_keys is None:
            loaded_keys = set()
        loaded_keys.add(key)
        scale = 1.0
        if f'{x}.gcmp_scale' in lora:
            scale = float(lora[f'{x}.gcmp_scale'].float().item())
            loaded_keys.add(f'{x}.gcmp_scale')
        return cls(loaded_keys, (lora[key], scale))

    @classmethod
    def create_train(cls, weight, *args, **kwargs):
        if weight.ndim != 2:
            return _NoOpDiff()
        coef = torch.zeros(coef_shape(weight.shape[0], weight.shape[1]), device=weight.device, dtype=torch.float32)
        return GCMPDiff(coef)

    def to_train(self):
        coef, scale = self.weights
        return GCMPDiff(coef.detach().clone().float(), scale)

    def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                         intermediate_dtype=torch.float32, original_weight=None):
        if weight.ndim != 2:
            log.warning('GCMP: %s is not a linear weight %s; skipped', key, tuple(weight.shape))
            return weight
        coef, scale = self.weights
        try:
            D = dense_delta(comfy.model_management.cast_to_device(coef, weight.device, torch.float32),
                            weight.shape[0], weight.shape[1], device=weight.device)
            weight += function((D * (strength * scale)).type(weight.dtype))
        except Exception as exc:
            log.error('GCMP: %s %s', key, exc)
        return weight

    def h(self, x, base_out):
        if not x.is_floating_point():
            return 0
        coef, scale = self.weights
        coef = coef.to(device=x.device)
        return (delta(x, coef, base_out.shape[-1]) * (scale * getattr(self, 'multiplier', 1.0))).to(base_out.dtype)


# ----------------------------------------------------------------------------- which layers to train
# ComfyUI's Train LoRA node adapts every linear layer and every bias/norm in the model. For GCMP we
# only adapt the projections inside the repeated transformer/UNet blocks (attention and MLP), and
# leave the global layers alone: timestep/text embeddings, modulation (adaLN) layers, the input
# patch layer and the output layer, plus all biases and norms. A full-rank change to those global
# layers shifts every block at once; on Krea 2 that damaged the images, while the same GCMP on
# the block projections is what matched LoRA on MOSS-Image.
_SKIP_TOKENS = ('emb', 'norm', 'adaln', 'modulation')


def is_gcmp_target(module_name, weight=None):
    if weight is not None and weight.ndim != 2:
        return False
    toks = module_name.lower().split('.')
    if toks and toks[0] == 'diffusion_model':
        toks = toks[1:]
    idx = [i + 1 for i, t in enumerate(toks)
           if ('block' in t or 'layer' in t) and not any(x in t for x in _SKIP_TOKENS)
           and i + 1 < len(toks) and toks[i + 1].isdigit()]
    if not idx:
        return False
    # only the part inside the block decides (a container like text_embedder.blocks.N is fine)
    for t in toks[idx[-1] + 1:]:
        if any(x in t for x in _SKIP_TOKENS) or t == 'mod' or t.startswith('mod_') or t.endswith('_mod'):
            return False
    return True


_CURRENT_ALGORITHM = [None]


def _trainer_modules():
    """Every loaded copy of ComfyUI's training module. ComfyUI loads its built-in nodes by file path
    (module name = the path), so the module the server uses is not 'comfy_extras.nodes_train'."""
    found = [m for m in list(sys.modules.values())
             if getattr(m, '__file__', None) and os.path.normpath(m.__file__).endswith(
                 os.path.join('comfy_extras', 'nodes_train.py')) and hasattr(m, '_setup_lora_adapters')]
    if not found:
        try:
            import comfy_extras.nodes_train as nt
            found = [nt]
        except Exception as exc:  # older ComfyUI without the training node
            log.info('GCMP: Train LoRA node not found (%s); loading still works', exc)
    return found


def _patch_trainer():
    """Make ComfyUI's Train LoRA node use GCMP only on block projections (see above)."""
    mods = _trainer_modules()
    for nt in mods:
        _patch_trainer_module(nt)
    if mods:
        log.info('GCMP: Train LoRA node patched (%d module copies)', len(mods))


def _patch_trainer_module(nt):
    if getattr(nt, '_gcmp_patched', False):
        return
    orig_weight, orig_bias = nt._create_weight_adapter, nt._create_bias_adapter

    def weight_adapter_(module, module_name, existing_weights, algorithm, lora_dtype, rank):
        if algorithm == 'GCMP' and not is_gcmp_target(module_name, module.weight):
            return _NoOpDiff(), {}
        return orig_weight(module, module_name, existing_weights, algorithm, lora_dtype, rank)

    def bias_adapter_(module, module_name, lora_dtype):
        if _CURRENT_ALGORITHM[0] == 'GCMP':
            return _NoOpDiff(), {}
        return orig_bias(module, module_name, lora_dtype)

    def with_algorithm(fn):
        def wrapped(mp, existing_weights, algorithm, *args, **kwargs):
            _CURRENT_ALGORITHM[0] = algorithm
            try:
                return fn(mp, existing_weights, algorithm, *args, **kwargs)
            finally:
                _CURRENT_ALGORITHM[0] = None
        return wrapped

    nt._create_weight_adapter, nt._create_bias_adapter = weight_adapter_, bias_adapter_
    nt._setup_lora_adapters = with_algorithm(nt._setup_lora_adapters)
    nt._setup_lora_adapters_bypass = with_algorithm(nt._setup_lora_adapters_bypass)
    nt._gcmp_patched = True


def register():
    """Add GCMP to ComfyUI's adapter registry and training node (idempotent)."""
    if GCMPAdapter not in weight_adapter.adapters:
        weight_adapter.adapters.append(GCMPAdapter)
    weight_adapter.adapter_maps['GCMP'] = GCMPAdapter
    _patch_trainer()
