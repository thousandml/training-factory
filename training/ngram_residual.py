"""Sharded n-gram embedding tables (Qwen4 MoE / Qwen3.8-Flash-Next) in a 16-bit residual.

The checkpoint stores each table as ``<...>.ngram_embedding.shard_<i>.weight`` pieces; Transformers
joins them along dim 0 into ``<...>.ngram_embedding.weight`` and keeps that parameter out of GPU
placement (``_no_placement_params``): lookups run where the table is, on the CPU. These helpers
do the same for Training Factory's CQ loader. Also: records and residual tensors of a speculative
MTP head are skipped when the Transformers model does not build one.
"""
import re

import torch

NGRAM_SHARD_RE = re.compile(r'^(?P<base>.+\.ngram_embedding)\.shard_(?P<i>\d+)\.weight$')


def ngram_part(key):
    """(table base name, shard index) for an n-gram shard key, else None."""
    m = NGRAM_SHARD_RE.match(key)
    return (m.group('base'), int(m.group('i'))) if m else None


def check_parts(parts):
    """parts: {base: {index: anything}} -> raises unless every table has shards 0..n-1."""
    for base, by_index in parts.items():
        want = set(range(len(by_index)))
        if set(by_index) != want:
            raise ValueError(f'{base}: n-gram shards {sorted(set(by_index) ^ want)[:5]} missing or unexpected')


def no_placement_names(model):
    """Parameter names Transformers keeps off the GPU (suffix patterns from _no_placement_params)."""
    suffixes = []
    for module in model.modules():
        suffixes += list(getattr(module, '_no_placement_params', None) or [])
    if not suffixes:
        return set()
    return {n for n, _ in model.named_parameters(remove_duplicate=False)
            if any(n == s or n.endswith('.' + s) for s in suffixes)}


def model_has_mtp(model):
    return any(n == 'mtp' or n.startswith('mtp.') or '.mtp.' in n for n, _ in model.named_modules())


def is_mtp_name(name):
    return name == 'mtp' or name.startswith('mtp.')


def drop_unmodeled_mtp(index, model):
    """Index without CQ records of an MTP head the model does not build (Transformers ignores
    the checkpoint's mtp.* tensors for these models). Returns (index, dropped count)."""
    if model_has_mtp(model):
        return index, 0
    kept = {k: v for k, v in index['layers'].items() if not is_mtp_name(k)}
    dropped = len(index['layers']) - len(kept)
    if not dropped:
        return index, 0
    out = dict(index)
    out['layers'] = kept
    return out, dropped


def load_tables(root, weight_map_files, parts, targets, resolve, dtype):
    """Assemble each sharded table into a CPU tensor of the model parameter's shape.

    parts: {base: {i: (filename, key)}}; resolve(name) -> model parameter name.
    Returns {parameter name: tensor}. Copies shard by shard (no second full-size copy)."""
    from safetensors import safe_open
    check_parts(parts)
    out = {}
    for base, by_index in parts.items():
        dest = resolve(base + '.weight')
        if dest is None or dest not in targets:
            raise ValueError(f'{base}: no matching n-gram embedding parameter in the model')
        shape = tuple(targets[dest].shape)
        table = torch.empty(shape, dtype=dtype)
        row = 0
        for i in range(len(by_index)):
            filename, key = by_index[i]
            with safe_open(str(root / filename), framework='pt', device='cpu') as f:
                piece = f.get_tensor(key)
            if piece.shape[1:] != shape[1:] or row + piece.shape[0] > shape[0]:
                raise ValueError(f'{key}: shard shape {list(piece.shape)} does not fit {dest} {list(shape)}')
            table[row:row + piece.shape[0]].copy_(piece)
            row += piece.shape[0]
            del piece
        if row != shape[0]:
            raise ValueError(f'{base}: shards have {row} rows, model expects {shape[0]}')
        out[dest] = table
    return out


def move_to_cuda_except(model, cpu_names):
    """model.to('cuda') while the named parameters stay on the CPU."""
    stash = {}
    for name in cpu_names:
        parent_name, _, attr = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        stash[name] = (parent, attr, getattr(parent, attr))
        setattr(parent, attr, torch.nn.Parameter(torch.empty(0), requires_grad=False))
    model.to('cuda')
    for parent, attr, value in stash.values():
        setattr(parent, attr, value)
    if cpu_names:
        # Tell the HF Trainer (and Accelerate) the model is already placed across devices, so it
        # doesn't move it to the GPU at startup -- which would bring the 38 GiB table back.
        dmap = {'': torch.cuda.current_device()}
        for name in cpu_names:
            dmap[name.rpartition('.')[0]] = 'cpu'
        model.hf_device_map = dmap
        model.is_parallelizable = True
        model.model_parallel = True
