"""GCMP as a network type for ostris/ai-toolkit.

With this extension installed, `network: type: gcmp` in an AI Toolkit config trains a GCMP adapter
instead of a LoRA. Nothing in AI Toolkit is edited: the extension wraps its LoRA network class when
AI Toolkit loads its extensions at the start of a job.

What it does
  * Adapts the attention and MLP projections inside the model's repeated blocks (the same layers
    as the ComfyUI integration). Timestep/text embeddings, modulation (adaLN) layers, the input and
    output layers, convolutions, biases and norms stay frozen.
  * Saves one tensor per adapted layer, "<layer name>.gcmp_coef", with AI Toolkit's usual key names,
    so the file loads in ComfyUI with the normal Load LoRA node once the GCMP node pack is installed.
  * Resuming, sampling during training (merged or not) and the multiplier all work as with LoRA.

Not supported yet: layer_offloading, DoRA/LoKr-only options and LoRM.
"""
import logging
import os
import sys
import weakref
import inspect

import torch

log = logging.getLogger('GCMP')

# ----------------------------------------------------------------------------- compiled GCMP module
CHUNK = 1024
_GCMP = None
_GCMP_ERROR = None


def repo_dir():
    """The training-factory checkout this extension belongs to (works when symlinked or copied)."""
    env = os.environ.get('THOUSANDML_TRAINING_FACTORY')
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


def training_dir():
    return os.path.join(repo_dir(), 'training')


def _lfs_pointers(folder):
    found = []
    try:
        names = os.listdir(folder)
    except OSError:
        return found
    for name in names:
        if not name.endswith(('.so', '.pyd')):
            continue
        path = os.path.join(folder, name)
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
    folder = training_dir()
    if not os.path.isdir(folder):
        _GCMP_ERROR = (f'GCMP is not available: {folder} does not exist. Symlink the extension from a '
                       'training-factory checkout, or set THOUSANDML_TRAINING_FACTORY to that checkout.')
        raise RuntimeError(_GCMP_ERROR)
    pointers = _lfs_pointers(folder)
    if pointers:
        _GCMP_ERROR = (f'GCMP is not available: the compiled files in {folder} are Git LFS placeholders '
                       f'({", ".join(pointers)}). Run "git pull" in training-factory, or '
                       '"git lfs install && git lfs pull".')
        raise RuntimeError(_GCMP_ERROR)
    if folder not in sys.path:
        sys.path.insert(0, folder)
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
        _GCMP_ERROR = (f'GCMP is not available: {exc}. The compiled GCMP files in {folder} must match '
                       f'this Python ({py}) and platform ({sys.platform}); see aitoolkit/README.md.')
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
        if flat.dtype == torch.bfloat16:
            raise
        y = gcmp_module().gcmp_delta(flat.to(torch.bfloat16), coef, int(out_features))
    return y.float().reshape(*lead, int(out_features))


@torch.no_grad()
def dense_delta(coef, out_features, in_features, device=None, chunk=CHUNK):
    """The adapter's dense weight change [out, in] in fp32."""
    device = device or coef.device
    gm = gcmp_module()
    if hasattr(gm, 'gcmp_dense'):  # direct form in current builds
        return gm.gcmp_dense(coef.to(device=device, dtype=torch.float32), int(out_features), int(in_features))
    coef = coef.to(device=device, dtype=torch.float32)
    D = torch.empty(out_features, in_features, device=device, dtype=torch.float32)
    for s in range(0, in_features, chunk):
        e = min(in_features, s + chunk)
        eye = torch.zeros(e - s, in_features, device=device, dtype=torch.float32)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1.0
        D[:, s:e] = delta(eye, coef, out_features).t()
    return D


# ----------------------------------------------------------------------------- which layers to adapt
# Same rule as the ComfyUI integration: only projections inside numbered blocks/layers, never the
# global embedding, modulation, input or output layers.
_SKIP_TOKENS = ('emb', 'norm', 'adaln', 'modulation')


def is_gcmp_target(module_name):
    toks = module_name.lower().split('.')
    idx = [i + 1 for i, t in enumerate(toks)
           if ('block' in t or 'layer' in t) and not any(x in t for x in _SKIP_TOKENS)
           and i + 1 < len(toks) and toks[i + 1].isdigit()]
    idx += [i for i, t in enumerate(toks) if t in ('mid_block', 'middle_block')]  # the one unnumbered block
    idx.sort()
    if not idx:
        return False
    for t in toks[idx[-1] + 1:]:
        if any(x in t for x in _SKIP_TOKENS) or t == 'mod' or t.startswith('mod_') or t.endswith('_mod'):
            return False
    return True


def _is_linear(module):
    w = getattr(module, 'weight', None)
    return (hasattr(module, 'in_features') and hasattr(module, 'out_features')
            and w is not None and getattr(w, 'ndim', 2) == 2)


# ----------------------------------------------------------------------------- the module
class _WeightView:
    """Stands in for lora_down / lora_up: AI Toolkit reads .weight (shape, device, dtype) from them."""

    def __init__(self, owner):
        self._owner = weakref.ref(owner)

    @property
    def weight(self):
        owner = self._owner()
        return owner.gcmp_coef if owner.gcmp_coef is not None else owner._empty


# filled in by the network wrapper while it builds the modules: id(torch module) -> dotted name
_MODULE_NAMES = {}


def make_module_class():
    from toolkit.network_mixins import ToolkitModuleMixin, broadcast_and_multiply

    class GCMPModule(ToolkitModuleMixin, torch.nn.Module):
        """GCMP on one linear layer, with the interface AI Toolkit expects from a LoRA module."""

        def __init__(self, lora_name, org_module, multiplier=1.0, lora_dim=4, alpha=1, dropout=None,
                     rank_dropout=None, module_dropout=None, network=None, **kwargs):
            self.can_merge_in = True
            ToolkitModuleMixin.__init__(self, network=network)
            torch.nn.Module.__init__(self)
            self.lora_name = lora_name
            self.orig_module_ref = weakref.ref(org_module)
            self.org_module = [org_module]
            self.multiplier = multiplier
            self.lora_dim = lora_dim
            self.full_rank = False
            self.scale = 1.0
            self.dropout = None
            self.rank_dropout = None
            self.module_dropout = None
            self.is_checkpointing = False
            name = _MODULE_NAMES.get(id(org_module), lora_name.replace('$$', '.'))
            self.gcmp_active = _is_linear(org_module) and is_gcmp_target(name)
            self.register_buffer('_empty', torch.zeros(0), persistent=False)
            if self.gcmp_active:
                self.out_features = int(org_module.out_features)
                self.in_features = int(org_module.in_features)
                self.gcmp_coef = torch.nn.Parameter(
                    torch.zeros(coef_shape(self.out_features, self.in_features), dtype=torch.float32))
            else:
                self.gcmp_coef = None
            self.lora_down = _WeightView(self)
            self.lora_up = _WeightView(self)

        def apply_to(self):
            self.org_forward = self.org_module[0].forward
            self.org_module[0].forward = self.forward

        def _coef_on(self, device):
            c = self.gcmp_coef
            return c if c.device == device else c.to(device)

        def forward(self, x, *args, **kwargs):
            network = self.network_ref()
            if (not network.is_active) or network.is_merged_in or network._multiplier == 0 \
                    or self.gcmp_coef is None:
                return self.org_forward(x, *args, **kwargs)
            out = self.org_forward(x, *args, **kwargs)
            if 'quanto' in type(x).__module__ and hasattr(x, 'dequantize'):
                x = x.dequantize()
            d = delta(x, self._coef_on(x.device), self.out_features)
            multiplier = network.torch_multiplier
            if multiplier is not None:
                if d.size(0) != multiplier.size(0) and multiplier.size(0) > 0 \
                        and d.size(0) % multiplier.size(0) == 0:
                    multiplier = multiplier.repeat_interleave(d.size(0) // multiplier.size(0))
                d = broadcast_and_multiply(d, multiplier.to(d.device, d.dtype))
            return out + d.to(out.dtype)

        @torch.no_grad()
        def merge_in(self, merge_weight=1.0):
            if not self.can_merge_in or self.gcmp_coef is None or not self.gcmp_coef.any():
                return
            om = self.org_module[0]
            from toolkit.lora_special import _dequantize_if_needed, _is_quantized_tensor
            if getattr(om, 'is_ostris_quantized', False):
                orig_dtype = om.ostris_orig_dtype
                base = om.ostris_quantizer.dequantize(om)
                quantized = True
            else:
                if 'weight._data' in om.state_dict():  # quanto: can't merge
                    return
                w = om.weight
                orig_dtype = w.dtype
                quantized = _is_quantized_tensor(w)
                base = _dequantize_if_needed(w).float()
            D = dense_delta(self.gcmp_coef, self.out_features, self.in_features, device=base.device)
            merged = base.float() + merge_weight * self.scale * D
            if quantized:
                from toolkit.util.quantize import get_torchao_config, requantize_module_weight
                requantize_module_weight(om, merged, orig_dtype, get_torchao_config(self._get_base_qtype()))
            else:
                om.weight.data = merged.to(om.weight.device, orig_dtype)

        def restart_params(self):
            return []

        def reset_weights(self):
            if self.gcmp_coef is not None:
                with torch.no_grad():
                    self.gcmp_coef.zero_()
            return []

        def extract_weight(self, *args, **kwargs):
            raise NotImplementedError('weight extraction is not supported for GCMP')

    return GCMPModule


# ----------------------------------------------------------------------------- training-data safety
def _safety():
    gcmp_module()  # puts the training folder (with gcmp_safety) on sys.path
    try:
        import gcmp_safety
    except Exception as exc:
        raise RuntimeError(f'GCMP training is blocked: the training-data safety check is missing ({exc}). '
                           'Update training-factory (git pull).') from exc
    return gcmp_safety


def check_process_data(process):
    """Check every dataset folder and sample prompt of a GCMP job before anything is loaded.
    GCMP may not be trained on sexual, nude, suggestive, violent or illegal material."""
    safety = _safety()
    for ds in list(getattr(process, 'datasets', None) or []) + list(getattr(process, 'datasets_reg', None) or []):
        folders = ds.folder_path if isinstance(ds.folder_path, (list, tuple)) else [ds.folder_path]
        folders = [f for f in folders if f]
        if not folders:
            raise safety.GCMPSafetyError(
                'GCMP training is blocked: GCMP checks training images before training, so datasets must '
                'use folder_path (local image folders).')
        ext = getattr(ds, 'caption_ext', None) or '.txt'
        for folder in folders:
            safety.check_folder(folder, caption_exts=tuple({ext, '.txt', '.caption'}))
        for extra in ('control_path', 'mask_path', 'inpaint_path'):
            paths = getattr(ds, extra, None)
            for path in (paths if isinstance(paths, (list, tuple)) else [paths]):
                if isinstance(path, str) and os.path.isdir(path):
                    safety.check_folder(path)
    prompts = []
    sc = getattr(process, 'sample_config', None)
    if sc is not None:
        prompts += [p for p in (getattr(sc, 'prompts', None) or []) if isinstance(p, str)]
        prompts += [getattr(x, 'prompt', '') for x in (getattr(sc, 'samples', None) or [])]
    safety.require_safe(texts=[p for p in prompts if p], source='sample prompts')


# ----------------------------------------------------------------------------- patch AI Toolkit
_SUFFIX = 'gcmp_coef'


def _is_gcmp(network_type):
    return str(network_type or '').lower() == 'gcmp'


def patch():
    from toolkit import lora_special
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess  # import first: patch all or nothing
    Net = lora_special.LoRASpecialNetwork
    if getattr(Net, '_gcmp_patched', False):
        return
    GCMPModule = make_module_class()
    sig = inspect.signature(Net.__init__)
    orig_init, orig_load = Net.__init__, Net.load_weights

    def __init__(self, *args, **kwargs):
        bound = sig.bind_partial(self, *args, **kwargs)
        if not _is_gcmp(bound.arguments.get('network_type', 'lora')):
            return orig_init(self, *args, **kwargs)
        gcmp_module()  # fail early with a clear message if GCMP can't load
        kwargs['module_class'] = GCMPModule
        _MODULE_NAMES.clear()
        roots = [bound.arguments.get('unet')]
        te = bound.arguments.get('text_encoder')
        roots += te if isinstance(te, (list, tuple)) else [te]
        for root in roots:
            if isinstance(root, torch.nn.Module):
                for name, m in root.named_modules():
                    _MODULE_NAMES.setdefault(id(m), name)
        try:
            orig_init(self, *args, **kwargs)
        finally:
            _MODULE_NAMES.clear()
        self.module_class = GCMPModule
        n_before = len(self.unet_loras) + len(self.text_encoder_loras)
        self.unet_loras = [m for m in self.unet_loras if getattr(m, 'gcmp_active', True)]
        self.text_encoder_loras = [m for m in self.text_encoder_loras if getattr(m, 'gcmp_active', True)]
        n = len(self.unet_loras) + len(self.text_encoder_loras)
        params = sum(m.gcmp_coef.numel() for m in self.unet_loras + self.text_encoder_loras)
        print(f'GCMP: adapting {n} block projections ({params:,} parameters); '
              f'{n_before - n} other layers left frozen')
        if n == 0:
            raise ValueError('GCMP found no block projections to adapt in this model')

    def load_weights(self, file, force_weight_mapping=False):
        if not _is_gcmp(getattr(self, 'network_type', None)) or not getattr(self, 'peft_format', False):
            return orig_load(self, file, force_weight_mapping)
        # peft-format files ("transformer.blocks.0.attn.to_q.gcmp_coef"): AI Toolkit's loader only
        # knows LoRA/LoKr suffixes, so map GCMP keys onto the modules here
        base = self.base_model_ref() if getattr(self, 'base_model_ref', None) is not None else None
        if isinstance(file, str):
            if base is not None and hasattr(base, 'load_lora'):
                weights = base.load_lora(file)
            elif os.path.splitext(file)[1] == '.safetensors':
                from safetensors.torch import load_file
                weights = load_file(file)
            else:
                weights = torch.load(file, map_location='cpu')
        else:
            weights = file
        if base is not None:
            weights = base.convert_lora_weights_before_load(weights)
        current = self.state_dict()
        load, extra = {}, {}
        for key, value in weights.items():
            if key.endswith('.' + _SUFFIX):
                k = key[:-len(_SUFFIX) - 1].replace('.', '$$') + '.' + _SUFFIX
                if k in current:
                    load[k] = value
                    continue
            extra[key] = value
        self.load_state_dict(load, False)
        print(f'GCMP: loaded {len(load)} adapter tensors' + (f', {len(extra)} other keys ignored' if extra else ''))
        return extra or None

    Net.__init__ = __init__
    Net.load_weights = load_weights
    Net._gcmp_patched = True

    orig_run = BaseSDTrainProcess.run

    def run(self, *args, **kwargs):
        if _is_gcmp(getattr(getattr(self, 'network_config', None), 'type', None)):
            check_process_data(self)
        return orig_run(self, *args, **kwargs)

    BaseSDTrainProcess.run = run
    print('GCMP: network type "gcmp" is available')
