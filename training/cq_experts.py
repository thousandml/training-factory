"""Frozen CQ routed experts for training MoE models (adapters train on the other layers).

The quantizer stores routed experts one CQ record per expert, named
``<expert tensor>.expert_<id>`` (for example ``model.layers.1.mlp.experts.up_proj.expert_0007``),
each quantized as its [out, in] matrix. Here those records become one CQ linear layer per
expert, held in a ``CQExpertBank`` that replaces the Transformers experts module's 3-D weight
tensors. Experts the quantizer rejected (quantization error above its limit) have no record;
the build stores them as full-precision fallbacks (``<expert tensor>.expert_<id>.weight`` in the
residual checkpoint), and they become ordinary frozen linear layers in the same bank. The experts stay frozen; gradients flow through them to the input, so adapters in
earlier layers still train.

Supported experts modules (by class name):
  ErgoExperts            up_proj [E, H, I] (stored [in, out]), ReLU^2, per-expert output RMSNorm
  Inkling2LoopExperts    gate_up_proj [E, 2I, H], softcapped SwiGLU, down_proj [E, H, I]
  Inkling2Experts        same as Inkling2LoopExperts
  Qwen4MoeTextExperts    gate_up_proj [E, 2I, H], SwiGLU (act(gate) * up), down_proj [E, H, I]
"""
import re
import types

import torch
from torch import nn

_EXPERT_RE = re.compile(r'^(?P<source>.+)\.expert_(?P<id>\d+)$')


def _meta(location):
    return location.get('meta') or {}


def is_expert_record(name, location):
    meta = _meta(location)
    return bool(_EXPERT_RE.match(name)) and (meta.get('slice_index') is not None or 'expert' in str(meta.get('target_kind', '')))


def split_expert_records(index):
    """(index without routed-expert records, {source tensor: {expert id: record name}})."""
    groups, kept = {}, {}
    for name, location in index['layers'].items():
        if is_expert_record(name, location):
            meta = _meta(location)
            m = _EXPERT_RE.match(name)
            source = meta.get('source_state_key') or m.group('source')
            eid = int(meta['slice_index']) if meta.get('slice_index') is not None else int(m.group('id'))
            groups.setdefault(source, {})[eid] = name
        else:
            kept[name] = location
    rest = dict(index)
    rest['layers'] = kept
    return rest, groups


def record_shape(location):
    meta = _meta(location)
    shape = meta.get('matrix_shape') or meta.get('original_shape')
    if not shape or len(shape) != 2:
        raise ValueError('expert record without a 2-D matrix_shape')
    return [int(shape[0]), int(shape[1])]


def _strip_weight(name):
    return name[:-7] if name.endswith('.weight') else name


class CQExpertBank(nn.Module):
    """w1[e]: first projection (up, or gate+up), w2[e]: down projection, one CQ layer each."""

    def __init__(self, w1, w2, num_experts):
        super().__init__()
        self.w1 = nn.ModuleList(w1)
        self.w2 = nn.ModuleList(w2)
        self.num_experts = num_experts

    def per_row(self, x, expert_ids, act):
        """One route per row: out[r] = w2[e](act(w1[e](x[r]))) with e = expert_ids[r]."""
        out = None
        for e in torch.unique(expert_ids).tolist():
            if e < 0 or e >= self.num_experts:
                continue
            rows = (expert_ids == e).nonzero(as_tuple=True)[0]
            h = self.w2[e](act(self.w1[e](x.index_select(0, rows))))
            if out is None:
                out = x.new_zeros((x.shape[0], h.shape[-1]), dtype=h.dtype)
            out = out.index_copy(0, rows, h)
        if out is None:
            out = x.new_zeros(x.shape)
        return out


# --------------------------------------------------------------------------- architectures
def _ergo_forward(self, hidden_states, top_k_index, top_k_weights):
    """ErgoExperts.forward with CQ experts: each route gets its expert's RMSNorm, then the
    routes are weighted and summed (as in Transformers)."""
    k = top_k_index.size(1)
    x = hidden_states.repeat_interleave(k, dim=0) if k > 1 else hidden_states
    flat = top_k_index.reshape(-1)
    act = self.act_fn
    routed = self.cq_bank.per_row(x, flat, lambda h: act(h))
    routed = self.post_expert_norm(routed, flat.clamp_max(self.num_experts - 1))
    routed = routed.view(*top_k_index.shape, hidden_states.shape[-1])
    return (routed * top_k_weights.unsqueeze(-1)).sum(1).to(hidden_states.dtype)


def _inkling_forward(self, hidden_states, top_k_index, top_k_weights):
    """Inkling2(Loop)Experts.forward with CQ experts (top-k outputs accumulated in fp32)."""
    final = torch.zeros_like(hidden_states, dtype=torch.float32)
    k = top_k_index.size(1)
    x = hidden_states.repeat_interleave(k, dim=0) if k > 1 else hidden_states
    flat = top_k_index.reshape(-1)
    routed = self.cq_bank.per_row(x, flat, self._apply_gate)
    weights = top_k_weights.reshape(-1, 1).to(torch.float32)
    valid = (flat >= 0) & (flat < self.num_experts)
    routed = routed.to(torch.float32) * weights * valid.unsqueeze(-1)
    tokens = torch.arange(hidden_states.shape[0], device=hidden_states.device).repeat_interleave(k)
    final.index_add_(0, tokens, routed)
    return final.to(hidden_states.dtype)


def _swiglu_forward(self, hidden_states, top_k_index, top_k_weights):
    """Experts.forward for fused gate_up SwiGLU experts (Qwen4 MoE) with CQ experts."""
    act_fn = self.act_fn

    def act(h):
        gate, up = h.chunk(2, dim=-1)
        return act_fn(gate) * up

    k = top_k_index.size(1)
    x = hidden_states.repeat_interleave(k, dim=0) if k > 1 else hidden_states
    flat = top_k_index.reshape(-1)
    routed = self.cq_bank.per_row(x, flat, act)
    valid = (flat >= 0) & (flat < self.num_experts)
    routed = routed * top_k_weights.reshape(-1, 1).to(routed.dtype) * valid.unsqueeze(-1)
    final = torch.zeros_like(hidden_states)
    tokens = torch.arange(hidden_states.shape[0], device=hidden_states.device).repeat_interleave(k)
    final.index_add_(0, tokens, routed.to(final.dtype))
    return final


ARCHITECTURES = {
    # in_out: the checkpoint stores this module's experts [E, in, out] (Ergo)
    'ErgoExperts': {'w1': 'up_proj', 'w2': 'down_proj', 'forward': _ergo_forward, 'in_out': True},
    'Inkling2LoopExperts': {'w1': 'gate_up_proj', 'w2': 'down_proj', 'forward': _inkling_forward},
    'Inkling2Experts': {'w1': 'gate_up_proj', 'w2': 'down_proj', 'forward': _inkling_forward},
    'Qwen4MoeTextExperts': {'w1': 'gate_up_proj', 'w2': 'down_proj', 'forward': _swiglu_forward},
}


def plan_banks(model, groups, fallback=None):
    """[(experts module name, w1 source, w2 source, num experts)] for every CQ experts module.

    fallback: {source tensor: set of expert ids stored in full precision}."""
    fallback = fallback or {}
    by_module = {}
    for source in set(groups) | set(fallback):
        parent, _, attr = _strip_weight(source).rpartition('.')
        by_module.setdefault(parent, {})[attr] = source
    plans = []
    modules = dict(model.named_modules())
    for parent, attrs in sorted(by_module.items()):
        module = modules.get(parent)
        if module is None:
            raise ValueError(f'CQ expert records for {parent}, which the model does not have')
        arch = ARCHITECTURES.get(type(module).__name__)
        if arch is None:
            raise ValueError(f'{parent}: CQ routed experts are not supported for {type(module).__name__} '
                             f'yet (supported: {sorted(ARCHITECTURES)})')
        if set(attrs) != {arch['w1'], arch['w2']}:
            raise ValueError(f'{parent}: CQ records cover {sorted(attrs)}, expected {arch["w1"]} and {arch["w2"]} '
                             '(a partly quantized experts module is not supported in training)')
        num = int(getattr(module, 'num_experts'))
        for role in ('w1', 'w2'):
            src = attrs[arch[role]]
            have = set(groups[src]) | set(fallback.get(src, ()))
            missing = sorted(set(range(num)) - have)
            if missing:
                raise ValueError(f'{src}: experts {missing[:5]}{"..." if len(missing) > 5 else ""} have neither a CQ '
                                 'record nor a full-precision fallback in the residual checkpoint')
        plans.append((parent, attrs[arch['w1']], attrs[arch['w2']], num))
    return plans


def dense_linear(weight, in_out, dtype, device):
    """Frozen full-precision expert as a linear layer (weight stored [out, in], or [in, out])."""
    w = weight.t() if in_out else weight
    layer = nn.Linear(w.shape[1], w.shape[0], bias=False, device='meta')
    layer.weight = nn.Parameter(w.to(device=device, dtype=dtype).contiguous(), requires_grad=False)
    return layer


def install(model, groups, make_linear, fallback=None, dtype=torch.float16, device_of=None):
    """Replace every CQ-covered experts module's 3-D weights with a CQExpertBank.

    make_linear(record name, experts module name) -> CQ linear module for that record.
    fallback: {source tensor: {expert id: full-precision weight}} for experts the quantizer
    rejected. Returns the set of checkpoint tensor names now served here (skip them as residuals).
    """
    fallback = fallback or {}
    replaced = set()
    plans = plan_banks(model, groups, {k: set(v) for k, v in fallback.items()})
    dense_count = 0
    for parent, w1_src, w2_src, num in plans:
        module = model.get_submodule(parent)
        arch = ARCHITECTURES[type(module).__name__]
        device = device_of(parent) if device_of else 'cpu'

        def build(src, e):
            nonlocal dense_count
            if e in groups.get(src, {}):
                return make_linear(groups[src][e], parent)
            dense_count += 1
            return dense_linear(fallback[src][e], arch.get('in_out', False), dtype, device)

        w1 = [build(w1_src, e) for e in range(num)]
        w2 = [build(w2_src, e) for e in range(num)]
        for attr in (arch['w1'], arch['w2']):
            if attr in module._parameters:
                del module._parameters[attr]
        module.cq_bank = CQExpertBank(w1, w2, num)
        module.forward = types.MethodType(arch['forward'], module)
        replaced.update({w1_src, w2_src})
    install.dense_count = dense_count
    return replaced


def fallback_keys(names, sources):
    """{residual key: (source tensor, expert id)} for full-precision expert fallbacks."""
    out = {}
    for name in names:
        m = _EXPERT_RE.match(_strip_weight(name))
        if m and name.endswith('.weight') and m.group('source') in sources:
            out[name] = (m.group('source'), int(m.group('id')))
    return out


def is_replaced(name, replaced):
    """True if a residual checkpoint tensor is one of the CQ-served expert tensors (or one of
    its sparse per-expert fallbacks)."""
    base = _strip_weight(name)
    if base in replaced:
        return True
    m = _EXPERT_RE.match(base)
    return bool(m and m.group('source') in replaced)
