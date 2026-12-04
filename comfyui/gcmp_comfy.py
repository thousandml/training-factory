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
import functools
import inspect
import logging
import os
import sys
import weakref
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


_WARNED_DENSE = False


_SHAPE_WARNED = set()


def _shape_ok(coef, out_features, in_features, key, where):
    """True if coef was trained for an [out, in] weight. ComfyUI hands calculate_weight a
    narrowed slice when a key maps onto part of a fused weight (offset patches), and bypass mode
    ignores offsets, so a mismatch is possible; skip that layer instead of applying wrong math."""
    expected = coef_shape(out_features, in_features)
    if tuple(coef.shape) == tuple(expected):
        return True
    if (key, where) not in _SHAPE_WARNED:
        _SHAPE_WARNED.add((key, where))
        hint = (' Bypass mode does not handle projections fused with others (neither does LoRA); '
                'load this adapter in merge mode.' if where == 'bypass' else '')
        log.error('GCMP: %s was trained for a different weight shape than the one here (%dx%d); this layer '
                  'is skipped.%s', key, out_features, in_features, hint)
    return False


def has_fast_dense():
    """True when the compiled GCMP module builds dense weights directly (one gather, no probes).
    Needed for low-VRAM mode, where ComfyUI re-applies adapters every time a layer is loaded."""
    global _WARNED_DENSE
    ok = hasattr(gcmp_module(), 'gcmp_dense')
    if not ok and not _WARNED_DENSE:
        _WARNED_DENSE = True
        log.warning('GCMP: this GCMP build has no fast dense path; loading adapters is slower and '
                    'low-VRAM mode will be slow. Update the node pack (git pull).')
    return ok


@torch.no_grad()
def dense_delta(coef, out_features, in_features, device=None, chunk=CHUNK, dtype=torch.float32):
    """The adapter's dense weight change [out, in] (dtype, default fp32)."""
    device = device or coef.device
    if has_fast_dense():
        return gcmp_module().gcmp_dense(coef.to(device=device, dtype=dtype), int(out_features), int(in_features))
    coef = coef.to(device=device, dtype=torch.float32)
    D = torch.empty(out_features, in_features, device=device, dtype=torch.float32)
    for s in range(0, in_features, chunk):
        e = min(in_features, s + chunk)
        eye = torch.zeros(e - s, in_features, device=device, dtype=torch.float32)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        D[:, s:e] = delta(eye, coef, out_features).t()
    return D.to(dtype)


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
        coef = self._coef_on(w.device)
        if has_fast_dense():  # differentiable gather
            D = gcmp_module().gcmp_dense(coef.float(), w.shape[0], w.shape[1])
        else:
            D = _DenseDelta.apply(coef, w.shape[0], w.shape[1], CHUNK)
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
        _ensure_trainer_patched()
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
        # With an offset, weight is already ComfyUI's narrowed view of a fused weight; the
        # in-place add below writes through the view into the full weight, as LoRA does.
        if not _shape_ok(coef, weight.shape[0], weight.shape[1], key, 'merge'):
            return weight
        try:
            if has_fast_dense():
                # Also the low-VRAM path: ComfyUI calls this every time the layer is loaded, with
                # weight in the compute dtype. The change is linear in coef, so scale coef first and
                # build one weight-sized tensor (the same memory as a LoRA patch).
                c = comfy.model_management.cast_to_device(coef, weight.device, intermediate_dtype)
                D = gcmp_module().gcmp_dense(c * (strength * scale), weight.shape[0], weight.shape[1])
                weight += function(D.type(weight.dtype))
            else:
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
        if not _shape_ok(coef, base_out.shape[-1], x.shape[-1], getattr(self, 'name', 'GCMP layer'), 'bypass'):
            return 0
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
    # No fallback import here: 'import comfy_extras.nodes_train' would create a second copy of the
    # module, not the one the server runs. If it is not loaded yet, the prompt hook patches it later.
    return found


# ----------------------------------------------------------------------------- training-data safety
# GCMP may not be trained on sexual, nude, suggestive, violent or illegal material (see the license's
# "Acceptable Use"). ComfyUI's Train LoRA node only receives latents, so the images and captions are
# recorded when MakeTrainingDataset encodes them, and checked when a GCMP training starts. Latents
# that did not come through MakeTrainingDataset are checked from a preview decoded from the latents.
_DATASET_RECORDS = {}
_MAX_RECORDS = 20000
_THUMB = 448


def _safety():
    gcmp_module()  # puts the training folder (with gcmp_safety) on sys.path
    try:
        import gcmp_safety
    except Exception as exc:
        raise RuntimeError(f'GCMP training is blocked: the training-data safety check is missing ({exc}). '
                           'Update the node pack (git pull).') from exc
    return gcmp_safety


def _thumb(img):
    """[1,H,W,C] or [H,W,C] float image -> uint8 [h,w,3] numpy, longest side <= _THUMB."""
    import numpy as np
    x = img[0] if img.ndim == 4 else img
    x = x[..., :3].detach().float().cpu()
    h, w = x.shape[:2]
    f = min(1.0, _THUMB / max(h, w))
    if f < 1.0:
        x = torch.nn.functional.interpolate(x.permute(2, 0, 1)[None], scale_factor=f, mode='area')[0].permute(1, 2, 0)
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def _record(latent, images, text):
    if len(_DATASET_RECORDS) > _MAX_RECORDS:
        for k in [k for k, (ref, _, _) in _DATASET_RECORDS.items() if ref() is None]:
            _DATASET_RECORDS.pop(k, None)
    _DATASET_RECORDS[id(latent)] = (weakref.ref(latent), [_thumb(i) for i in images], text)


def _lookup(latent):
    rec = _DATASET_RECORDS.get(id(latent))
    if rec is not None and rec[0]() is latent:
        return rec
    return None


def _latent_preview(model, samples):
    """Rough RGB previews of latents, from the model's latent-to-RGB factors."""
    fmt = getattr(getattr(model, 'model', None), 'latent_format', None)
    factors = getattr(fmt, 'latent_rgb_factors', None)
    if factors is None:
        return None
    x = samples.detach().float().cpu()
    if x.ndim == 5:  # [B,C,T,H,W] -> first frame
        x = x[:, :, 0]
    f = torch.tensor(factors, dtype=torch.float32)  # [C,3]
    if f.shape[0] != x.shape[1]:
        return None
    rgb = torch.einsum('bchw,cr->brhw', x, f)
    bias = getattr(fmt, 'latent_rgb_factors_bias', None)
    if bias is not None:
        rgb = rgb + torch.tensor(bias, dtype=torch.float32)[None, :, None, None]
    rgb = ((rgb + 1) / 2).clamp(0, 1)
    rgb = torch.nn.functional.interpolate(rgb, size=(_THUMB // 2, _THUMB // 2), mode='bilinear')
    return [_thumb(r.permute(1, 2, 0)) for r in rgb]


def check_training_data(model, latents):
    """Refuse GCMP training on images/captions that are not allowed. latents: list of LATENT dicts."""
    safety = _safety()
    images, texts, unknown = [], [], 0
    for item in latents:
        samples = item.get('samples') if isinstance(item, dict) else item
        if samples is None:
            continue
        rec = _lookup(samples)
        if rec is not None:
            images += rec[1]
            if rec[2]:
                texts.append(rec[2])
            continue
        unknown += 1
        prev = _latent_preview(model, samples)
        if prev is None:
            raise safety.GCMPSafetyError(
                'GCMP training is blocked: the training images could not be checked. Encode the images '
                'in this workflow with the Make Training Dataset node so GCMP can check them.')
        images += prev
    if unknown:
        log.info('GCMP safety: %d latent batches came from outside Make Training Dataset; checking previews', unknown)
    safety.require_safe(images=images, texts=texts, source='ComfyUI training dataset')


def _dataset_modules():
    return [m for m in list(sys.modules.values())
            if getattr(m, '__file__', None) and os.path.normpath(m.__file__).endswith(
                os.path.join('comfy_extras', 'nodes_dataset.py')) and hasattr(m, 'MakeTrainingDataset')]


def _wrap_classmethod(cls, name, make):
    orig = getattr(cls, name).__func__
    new = make(orig)
    functools.update_wrapper(new, orig)
    setattr(cls, name, classmethod(new))


def _patch_dataset_module(nd):
    cls = nd.MakeTrainingDataset
    if getattr(cls, '_gcmp_safety_patched', False):
        return

    def make(orig):
        def execute(cls, images, vae, clip, texts=None, **kwargs):
            out = orig(cls, images, vae, clip, texts=texts, **kwargs)
            try:
                lat = out.args[0] if hasattr(out, 'args') else out[0]
                tx = list(texts or [])
                if len(tx) == 1 and len(images) > 1:
                    tx = tx * len(images)
                for i, (img, entry) in enumerate(zip(images, lat)):
                    _record(entry['samples'], [img], tx[i] if i < len(tx) else '')
            except Exception as exc:  # recording must never break dataset building
                log.warning('GCMP safety: could not record training images (%s)', exc)
            return out
        return execute

    _wrap_classmethod(cls, 'execute', make)
    cls._gcmp_safety_patched = True


def _patch_train_node(nt):
    cls = getattr(nt, 'TrainLoraNode', None)
    if cls is None or getattr(cls, '_gcmp_safety_patched', False):
        return

    def make(orig):
        sig = inspect.signature(orig)

        def execute(cls, *args, **kwargs):
            bound = sig.bind_partial(cls, *args, **kwargs).arguments
            algorithm = bound.get('algorithm')
            algorithm = algorithm[0] if isinstance(algorithm, (list, tuple)) and algorithm else algorithm
            if algorithm == 'GCMP':
                model = bound.get('model')
                model = model[0] if isinstance(model, (list, tuple)) else model
                check_training_data(model, bound.get('latents') or [])
            return orig(cls, *args, **kwargs)
        return execute

    _wrap_classmethod(cls, 'execute', make)
    cls._gcmp_safety_patched = True


def _patch_trainer():
    """Make ComfyUI's Train LoRA node use GCMP only on block projections (see above)."""
    mods = _trainer_modules()
    for nt in mods:
        _patch_trainer_module(nt)
    for nd in _dataset_modules():
        _patch_dataset_module(nd)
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
    _patch_train_node(nt)
    nt._gcmp_patched = True


def _ensure_trainer_patched():
    """Called when a GCMP training starts. Normally the prompt hook has patched the Train LoRA
    node already; if it could not (no server, unusual load order), patch now and stop this run,
    because it started without GCMP's layer selection and training-data check."""
    unpatched = [m for m in _trainer_modules() if not getattr(m, '_gcmp_patched', False)]
    if not unpatched and _trainer_modules():
        return
    _patch_trainer()
    raise RuntimeError('GCMP: the Train LoRA node was not set up for GCMP when this run started. It is '
                       'now; queue the workflow again.')


def _on_prompt(json_data):
    # Runs for every queued prompt, after all of ComfyUI's built-in nodes have loaded, so the
    # patch no longer depends on the order custom nodes and comfy_extras are imported in.
    try:
        _patch_trainer()
    except Exception as exc:
        log.warning('GCMP: could not patch the Train LoRA node (%s)', exc)
    return json_data


_PROMPT_HOOK = [False]


def _install_prompt_hook():
    if _PROMPT_HOOK[0]:
        return
    try:
        from server import PromptServer
        PromptServer.instance.add_on_prompt_handler(_on_prompt)
        _PROMPT_HOOK[0] = True
    except Exception as exc:  # no server (scripts, tests): create_train still checks
        log.info('GCMP: no prompt server to hook (%s); patching at import and on first training', exc)


def register():
    """Add GCMP to ComfyUI's adapter registry and training node (idempotent)."""
    if GCMPAdapter not in weight_adapter.adapters:
        weight_adapter.adapters.append(GCMPAdapter)
    weight_adapter.adapter_maps['GCMP'] = GCMPAdapter
    _patch_trainer()
    _install_prompt_hook()
