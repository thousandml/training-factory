"""Strict loader for local CQ safetensor checkpoints and HF linear names."""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from cq_linear import CQLinear, CQOutputSlice
from model_factory import causal_lm_skeleton
from checkpoint_layout import plan_records
from text_only_layout import text_only_index
from residual_names import resolve_residual
from residual_placeholders import is_cq_placeholder


def load_model(path, mapping_path=None, trust_remote_code=False, *, text_only=False, split_model=False):
    """Load a CQ checkpoint on the current GPU, or (split_model) spread over all visible GPUs."""
    root = Path(path)
    quant = root / 'quantization_data'
    index = json.loads((quant / 'cq_shards.json').read_text())
    index_all = index
    if index.get('format') != 'cq_safetensors_shards_v1':
        raise ValueError('Convert to cq_safetensors_shards_v1 before training')
    names = set(json.loads((quant / '_layers.json').read_text()))
    if names != set(index['layers']):
        raise ValueError('Manifest and shard index disagree')
    mapping = json.loads(Path(mapping_path).read_text()) if mapping_path else {}
    if set(mapping) - names:
        raise ValueError('Mapping contains unknown record names')
    model, cfg = causal_lm_skeleton(root, trust_remote_code=trust_remote_code, text_only=text_only)
    # Routed MoE experts: one CQ record per expert, served by cq_experts (not plan_records).
    import cq_experts
    import ngram_residual
    index, mtp_dropped = ngram_residual.drop_unmodeled_mtp(index, model)
    if mtp_dropped:
        print(f'skipping {mtp_dropped} CQ records of the MTP head (not part of the Transformers model)')
    index, expert_groups = cq_experts.split_expert_records(index)
    cpu_params = ngram_residual.no_placement_names(model)
    dmap = None
    if split_model:
        import multi_gpu
        dmap = multi_gpu.split_device_map(model)
        print(f'multi-GPU: CQ model split as {multi_gpu.describe(dmap)}')

    if split_model and cpu_params:
        raise ValueError('--split-model does not support models with a CPU-resident n-gram table yet; '
                         'use one GPU (the table stays in system RAM)')

    def device_of(name):
        if name in cpu_params:
            return torch.device('cpu')
        if dmap is None:
            return torch.device('cuda')
        return multi_gpu.device_for(name, dmap)
    linears = {name: [module.out_features, module.in_features]
               for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    plans = plan_records(text_only_index(index, linears, text_only=text_only), linears, mapping, skip_unmodeled_auxiliary=text_only)
    destinations = set()
    for plan in plans:
        record_name = plan['record']
        location = index['layers'][record_name]
        filename = plan['filename']
        if not filename:
            raise ValueError(f'Missing shard filename for {record_name}')
        shard = root / filename
        if not shard.is_file():
            shard = quant / filename
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            rec = {k: f.get_tensor(v) for k, v in location['tensor_keys'].items()}
        rec = pack_record(rec, plan['shape'])
        m, n = plan['shape']
        base = CQLinear(n, m, rec, device=device_of(plan['destinations'][0]))
        base._cq_fused_expected = len(plan['destinations'])
        base.cq_record = record_name  # adapters are keyed by CQ record + row range
        for name, (start, end) in zip(plan['destinations'], plan['slices']):
            old = model.get_submodule(name)
            if len(plan['destinations']) == 1:
                new = base
                if old.bias is not None:
                    new.bias = torch.empty(old.out_features, device='meta', dtype=torch.float16)
            else:
                new = CQOutputSlice(base, start, end, has_bias=old.bias is not None)
            parent_name, _, attr = name.rpartition('.')
            setattr(model.get_submodule(parent_name) if parent_name else model, attr, new)
            destinations.add(name)
        print(f"CQ {record_name} -> {list(zip(plan['destinations'], plan['slices']))}")
    def expert_linear(record_name, module_name):
        location = index_all['layers'][record_name]
        shard = root / location['filename']
        if not shard.is_file():
            shard = quant / location['filename']
        m, n = cq_experts.record_shape(location)
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            rec = {k: f.get_tensor(v) for k, v in location['tensor_keys'].items()}
        layer = CQLinear(n, m, pack_record(rec, [m, n]), device=device_of(module_name))
        layer.cq_record = record_name
        return layer
    residual_index = root / 'model.safetensors.index.json'
    if residual_index.exists():
        weight_map = json.loads(residual_index.read_text())['weight_map']
        files = sorted(set(weight_map.values()))
    else:
        weight_map, files = None, ['model.safetensors']
    expert_sources = set()
    if expert_groups:
        # Experts the quantizer rejected are stored in full precision as <tensor>.expert_<id>.weight.
        fallback = {}
        if weight_map is not None:
            parents = {s.rpartition('.')[0] for s in expert_groups}
            candidates = {k: v for k, v in weight_map.items() if '.expert_' in k and k.rpartition('.expert_')[0].rpartition('.')[0] in parents}
            for key, (src, eid) in cq_experts.fallback_keys(candidates, {k.rpartition('.expert_')[0] for k in candidates}).items():
                with safe_open(str(root / weight_map[key]), framework='pt', device='cpu') as f:
                    fallback.setdefault(src, {})[eid] = f.get_tensor(key)
        expert_sources = cq_experts.install(model, expert_groups, expert_linear, fallback=fallback,
                                            dtype=torch.float16, device_of=device_of)
        print(f'CQ experts: {len(expert_sources) // 2} MoE layers, '
              f'{sum(len(g) for g in expert_groups.values())} experts in CQ'
              + (f', {cq_experts.install.dense_count} in full precision (above the quantizer error limit)'
                 if cq_experts.install.dense_count else ''))
    model._cq_load_report = plans
    # Assign all aliases of tied parameters to the same loaded tensor.
    aliases = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(param), []).append(name)
    alias_lookup = {name: group for group in aliases.values() for name in group}
    residual_targets = {**dict(model.named_parameters(remove_duplicate=False)),
                        **dict(model.named_buffers(remove_duplicate=False))}
    ngram_parts = {}
    for filename in files:
        with safe_open(str(root / filename), framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.endswith('.weight') and key[:-7] in destinations:
                    continue
                if expert_sources and cq_experts.is_replaced(key, expert_sources):
                    continue
                part = ngram_residual.ngram_part(key)
                if part is not None:
                    ngram_parts.setdefault(part[0], {})[part[1]] = (filename, key)
                    continue
                destination = resolve_residual(key, residual_targets, text_only=text_only)
                if destination is None:
                    continue
                if is_cq_placeholder(key, f.get_slice(key).get_shape(), destination, destinations):
                    continue
                parent_name, _, attr = destination.rpartition('.')
                try:
                    parent = model.get_submodule(parent_name) if parent_name else model
                except AttributeError as e:
                    raise ValueError(f'Unexpected residual key {key}') from e
                if not hasattr(parent, attr):
                    raise ValueError(f'Unexpected residual key {key}')
                tensor = f.get_tensor(key).to(device_of(destination))
                if tensor.is_floating_point():
                    tensor = tensor.half()
                old = getattr(parent, attr)
                if tuple(old.shape) != tuple(tensor.shape):
                    raise ValueError(f'Residual shape mismatch: {key} -> {destination}; checkpoint_shape={list(tensor.shape)}, model_shape={list(old.shape)}, destination_quantized={destination.removesuffix(".weight") in destinations}')
                value = torch.nn.Parameter(tensor, requires_grad=False) if isinstance(old, torch.nn.Parameter) else tensor
                for alias in alias_lookup.get(destination, [destination]):
                    p, _, a = alias.rpartition('.')
                    setattr(model.get_submodule(p) if p else model, a, value)
    if ngram_parts:
        tables = ngram_residual.load_tables(
            root, files, ngram_parts, residual_targets,
            lambda n: resolve_residual(n, residual_targets, text_only=text_only), torch.float16)
        for destination, table in tables.items():
            value = torch.nn.Parameter(table, requires_grad=False)
            for alias in alias_lookup.get(destination, [destination]):
                p, _, a = alias.rpartition('.')
                setattr(model.get_submodule(p) if p else model, a, value)
            gib = table.numel() * table.element_size() / 2**30
            where = 'system RAM' if destination in cpu_params else 'the GPU'
            print(f'n-gram table {destination}: {list(table.shape)}, {gib:.1f} GiB in {where}')
    missing = [name for name, value in list(model.named_parameters()) + list(model.named_buffers()) if value.is_meta]
    if missing:
        raise ValueError(f'Unloaded tensors: {missing[:30]}')
    if not destinations:
        raise ValueError('No CQ linear layers found')
    if dmap is None:
        ngram_residual.move_to_cuda_except(model, cpu_params)
    else:
        from accelerate import dispatch_model
        model = dispatch_model(model, device_map=dmap)
        multi_gpu.mark_model_parallel(model, dmap)
        multi_gpu.pin_layer_devices(model, dmap)
        multi_gpu.activate_copy_routing()
    model.requires_grad_(False)
    model.config.use_cache = False
    return model


def pack_record(rec, shape):
    """Match _load_cq_record_into_packed's exact 520-byte layout."""
    m, n = shape
    b = (m * ((n + 31) // 32 * 32) + 1023) // 1024
    if 'packed_all' not in rec:
        packed = torch.zeros(b, 520, dtype=torch.uint8)
        for key, width, offset in [('SigRec1_select_packed', 7, 0),
                                   ('SigRec2_select_packed', 12, 8),
                                   ('SigRec3_select_packed', 29, 20),
                                   ('SigRec4_select_packed', 83, 52)]:
            value = rec[key]
            if value.dtype != torch.uint8 or tuple(value.shape) != (b, width):
                raise ValueError(f'Invalid {key} shape/dtype')
            packed[:, offset:offset + width].copy_(value)
        x = rec['X567_packed']
        if x.dtype != torch.uint8 or tuple(x.shape) != (3 * b, 128):
            raise ValueError('Invalid X567_packed shape/dtype')
        for i, offset in enumerate((136, 264, 392)):
            packed[:, offset:offset + 128].copy_(x[i*b:(i+1)*b])
        rec = dict(rec, packed_all=packed)
    return rec
