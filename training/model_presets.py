"""Per-architecture settings for fine-tuning: adapter targets, loader class and target matching.

Targets are projection names. A plain name (``q_proj``) matches any module whose last name
component is that name, as before. A dotted name (``q_proj.linear``) matches modules whose name
ends with it, for architectures whose projections are wrapped (Inkling 2 keeps its projection
weight in ``self_attn.q_proj.linear``).
"""
import json
import os

import torch

# Language-model layers only: adapters never go on vision/audio towers, routers or the
# 3-D routed-expert tensors (those are parameters, not nn.Linear modules).
TOWERS = {'visual', 'vision', 'vision_tower', 'vision_model', 'audio', 'audio_tower', 'audio_model'}
NEVER = {'gate', 'router', 'lm_head', 'embed_tokens'}

DEFAULT_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

# Inkling's small control layers (loop message/forget gates, attention sinks, relative position
# bias, short-conv weights) and the vision encoder stay in 16-bit under NF4, as they do in CQ.
# With every linear layer in NF4 the untrained loss was ~4.3 (vs ~2 in 16-bit). Transformers matches these as regexes
# from the start of the module name (see quantizers_utils.should_convert_module).
INKLING_NF4_SKIP = [
    r'.*message_gate\..*',
    r'.*\.sink_proj',
    r'.*\.relative_position_bias\..*',
    r'.*\.sconv\..*',
    r'model\.vision_tower',
]

PRESETS = {
    # Amazon Ergo: fused qkv attention, a dense ReLU^2 MLP in the leading layer, and a shared
    # expert in every MoE layer (up/down). The router is mlp.gate.linear and is never targeted.
    'ergo': {
        'targets': ['qkv_proj', 'o_proj', 'up_proj', 'down_proj'],
        'loader': 'causal_lm',
        # Transformers' Ergo layer casts its attention input to o_proj.weight.dtype, which is
        # uint8 for a 4-bit layer; keeping o_proj in 16-bit keeps that dtype a float.
        'nf4_skip': ['o_proj'],
    },
    # Thinking Machines Inkling 2 Mini (looped) and Inkling 2: attention projections are
    # wrapped in .linear; every feed-forward layer is a routed MoE (no dense MLP to target).
    'inkling2_loop': {
        'targets': ['q_proj.linear', 'k_proj.linear', 'v_proj.linear', 'o_proj.linear'],
        'loader': 'multimodal_lm',
        'nf4_skip': INKLING_NF4_SKIP,
    },
    'inkling2': {
        'targets': ['q_proj.linear', 'k_proj.linear', 'v_proj.linear', 'o_proj.linear'],
        'loader': 'multimodal_lm',
        'nf4_skip': INKLING_NF4_SKIP,
    },
}

# Architectures Unsloth does not load; the trainers use standard Hugging Face loading for them.
NO_UNSLOTH = {'ergo', 'inkling2_loop', 'inkling2', 'inkling2_loop_text', 'inkling2_text'}


def model_type_of(model):
    """model_type from a local folder or Hub id (without loading weights); '' if unknown."""
    if not model:
        return ''
    path = os.path.join(str(model), 'config.json')
    if os.path.isfile(path):
        try:
            with open(path) as f:
                return str(json.load(f).get('model_type') or '')
        except (OSError, ValueError):
            return ''
    try:
        from transformers import AutoConfig
        return str(getattr(AutoConfig.from_pretrained(model), 'model_type', '') or '')
    except Exception:
        return ''


def preset(model_type):
    return PRESETS.get(model_type, {})


def default_targets(model_type):
    return list(preset(model_type).get('targets', DEFAULT_TARGETS))


def parse_targets(spec, model_type=''):
    """--targets value -> list. Empty or 'auto' picks the architecture's default."""
    if spec is None or str(spec).strip() in ('', 'auto'):
        return default_targets(model_type)
    if isinstance(spec, (list, tuple)):
        return [t for t in spec if t]
    return [t.strip() for t in str(spec).split(',') if t.strip()]


def matches(name, targets, skip_towers=True):
    """True if module ``name`` is one of the targets (leaf name or dotted suffix).

    skip_towers: never match inside vision/audio towers (the 16-bit/NF4 trainers' rule; the
    CQ trainer keeps its earlier behavior and passes False)."""
    parts = name.split('.')
    if skip_towers and not TOWERS.isdisjoint(parts):
        return False
    for t in targets:
        if '.' in t:
            if name == t or name.endswith('.' + t):
                return True
        elif parts[-1] == t:
            return True
    return False


def leaf_names(targets):
    """Leaf names to hand to inject_gcmp (which matches the last name component)."""
    return sorted({t.split('.')[-1] for t in targets})


def include_fn(targets, skip_towers=True):
    """inject_gcmp include(name) filter: the exact (dotted) targets."""
    return lambda name: matches(name, targets, skip_towers)


def is_linear(module):
    return isinstance(module, torch.nn.Linear) or type(module).__name__ in ('Linear4bit', 'Linear8bitLt')


def target_module_names(model, targets):
    """Full names of the nn.Linear modules the targets select."""
    return [n for n, m in model.named_modules() if is_linear(m) and matches(n, targets)]


def nf4_skip_modules(model_type):
    """Modules bitsandbytes must leave in 16-bit for this architecture (plus the output layer)."""
    return ['lm_head'] + list(preset(model_type).get('nf4_skip', []))


def loader_classes(model_type):
    """Transformers Auto classes to try, most specific first."""
    import transformers
    order = []
    kind = preset(model_type).get('loader')
    names = {
        'causal_lm': ['AutoModelForCausalLM'],
        'multimodal_lm': ['AutoModelForMultimodalLM', 'AutoModelForImageTextToText', 'AutoModelForCausalLM'],
    }.get(kind, ['AutoModelForCausalLM', 'AutoModelForImageTextToText', 'AutoModelForMultimodalLM'])
    for n in names:
        cls = getattr(transformers, n, None)
        if cls is not None and cls not in order:
            order.append(cls)
    return order
