"""Architecture-specific facts the CQ quantizer needs about Hugging Face checkpoints.

Most models store linear weights as [out, in] and routed experts as [experts, out, in]. The
exceptions, and tensors that look like linear layers but must stay in full precision, are
listed here by model_type (the "model_type" in config.json).
"""

# Routed-expert tensors stored as [experts, in, out] (Transformers "transposed" experts).
EXPERTS_IN_OUT = {
    'ergo': ('.mlp.experts.up_proj', '.mlp.experts.down_proj'),
}

# Never quantize: routers, small low-rank controllers, and towers the serving runtime keeps
# in full precision.
EXTRA_EXCLUDES = {
    'ergo': ['.mlp.gate.linear', 'e_score_correction_bias', 'post_expert_norm', 'residual_gate'],
    'inkling2_loop': ['.mlp.gate.', '_message_gate.', 'message_input', 'sink_proj',
                      'relative_position_bias.proj', 'vision_tower', 'sconv', 'conv1d'],
    'inkling2': ['.mlp.gate.', 'sink_proj', 'relative_position_bias.proj', 'vision_tower',
                 'sconv', 'conv1d'],
}


def extra_excludes(model_type):
    return list(EXTRA_EXCLUDES.get(str(model_type or ''), []))


def experts_in_out(model_type, name):
    """True if this rank-3 expert tensor is stored [experts, in, out]."""
    base = name.removesuffix('.weight')
    return any(base.endswith(s) for s in EXPERTS_IN_OUT.get(str(model_type or ''), ()))
