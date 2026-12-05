"""Audit real CQ safetensor headers and HF mapping without CUDA/kernel imports."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open
import torch
from model_factory import causal_lm_skeleton
from checkpoint_layout import plan_records
from text_only_layout import text_only_index
from residual_names import resolve_residual
from residual_placeholders import is_cq_placeholder


def inspect(path, mapping_path=None, *, text_only=False, trust_remote_code=False):
    root = Path(path)
    index = json.loads((root / 'quantization_data/cq_shards.json').read_text())
    if index.get('format') != 'cq_safetensors_shards_v1':
        raise ValueError('Expected cq_safetensors_shards_v1, not PT/pickle storage')
    names = json.loads((root / 'quantization_data/_layers.json').read_text())
    if len(names) != len(set(names)) or set(names) != set(index['layers']):
        raise ValueError('Manifest duplicates or shard-index mismatch')
    model, cfg = causal_lm_skeleton(root, text_only=text_only, trust_remote_code=trust_remote_code)
    import cq_experts
    import ngram_residual
    index, mtp_dropped = ngram_residual.drop_unmodeled_mtp(index, model)
    index_all = index
    index, expert_groups = cq_experts.split_expert_records(index)
    fallback_ids = {}
    residual_index = root / 'model.safetensors.index.json'
    if expert_groups and residual_index.exists():
        weight_map = json.loads(residual_index.read_text())['weight_map']
        cands = {k: v for k, v in weight_map.items() if '.expert_' in k}
        for key, (src, eid) in cq_experts.fallback_keys(cands, {k.rpartition('.expert_')[0] for k in cands}).items():
            fallback_ids.setdefault(src, set()).add(eid)
    expert_plans = cq_experts.plan_banks(model, expert_groups, fallback_ids) if expert_groups else []
    expert_sources = {src for _, w1, w2, _ in expert_plans for src in (w1, w2)}
    expert_param_names = set(expert_sources)
    linears = {n: [m.out_features,m.in_features] for n,m in model.named_modules() if isinstance(m,torch.nn.Linear)}
    mapping = json.loads(Path(mapping_path).read_text()) if mapping_path else {}
    plans = plan_records(text_only_index(index, linears, text_only=text_only),linears,mapping, skip_unmodeled_auxiliary=text_only)
    quantized = {n for p in plans for n in p['destinations']}
    for plan in plans:
        loc = index['layers'][plan['record']]
        if not plan['filename']:
            raise ValueError(f"Missing filename for {plan['record']}")
        shard = root / plan['filename']
        if not shard.is_file():
            shard = root / 'quantization_data' / plan['filename']
        m,n = plan['shape']
        b = (m*((n+31)//32*32)+1023)//1024
        with safe_open(str(shard),framework='pt',device='cpu') as f:
            keys = loc['tensor_keys']
            expected = {'packed_all':[b,520]} if 'packed_all' in keys else {
                'SigRec1_select_packed':[b,7], 'SigRec2_select_packed':[b,12],
                'SigRec3_select_packed':[b,29], 'SigRec4_select_packed':[b,83],
                'X567_packed':[3*b,128]}
            for logical, shape in expected.items():
                view = f.get_slice(keys[logical])
                if view.get_shape() != shape or view.get_dtype() != 'U8':
                    raise ValueError(f"{plan['record']}: invalid {logical} header")
            for scale in ('u_W','std_W'):
                view = f.get_slice(keys[scale])
                shape = view.get_shape()
                if any(d != 1 for d in shape) or view.get_dtype() not in ('F16','BF16','F32','F64'):
                    raise ValueError(f"{plan['record']}: invalid {scale} header")
        plan['verified_shard'] = str(shard)
    for group in expert_groups.values():
        for record in group.values():
            loc = index_all['layers'][record]
            m, n = cq_experts.record_shape(loc)
            if m <= 0 or n <= 0 or m % 2:
                raise ValueError(f'{record}: unsupported expert geometry [{m}, {n}]')
            if not ((root / loc['filename']).is_file() or (root / 'quantization_data' / loc['filename']).is_file()):
                raise ValueError(f'{record}: missing shard {loc["filename"]}')
    residual_index = root / 'model.safetensors.index.json'
    files = sorted(set(json.loads(residual_index.read_text())['weight_map'].values())) if residual_index.exists() else ['model.safetensors']
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    targets = {**parameters,**buffers}
    loaded = set()
    covered_alias_ids = set()
    ngram_rows = {}
    for filename in files:
        with safe_open(str(root / filename),framework='pt',device='cpu') as f:
            for name in f.keys():
                if name.endswith('.weight') and name[:-7] in quantized:
                    continue
                if expert_sources and cq_experts.is_replaced(name, expert_sources):
                    continue
                part = ngram_residual.ngram_part(name)
                if part is not None:
                    shape = f.get_slice(name).get_shape()
                    ngram_rows.setdefault(part[0], {})[part[1]] = shape
                    continue
                destination = resolve_residual(name, targets, text_only=text_only)
                if destination is None:
                    continue
                shape = f.get_slice(name).get_shape()
                if is_cq_placeholder(name, shape, destination, quantized):
                    continue
                if list(targets[destination].shape) != shape:
                    raise ValueError(f'Residual shape mismatch: {name} -> {destination}; checkpoint_shape={f.get_slice(name).get_shape()}, model_shape={list(targets[destination].shape)}, destination_quantized={destination.removesuffix(".weight") in quantized}. Check whether this projection is represented by a fused CQ record or has an architecture-specific layout.')
                loaded.add(destination)
                covered_alias_ids.add(id(targets[destination]))
    ngram_report = {}
    if ngram_rows:
        ngram_residual.check_parts(ngram_rows)
        for base, by_index in ngram_rows.items():
            dest = resolve_residual(base + '.weight', targets, text_only=text_only)
            if dest is None or dest not in targets:
                raise ValueError(f'{base}: no matching n-gram embedding parameter in the model')
            want = list(targets[dest].shape)
            rows = sum(s[0] for s in by_index.values())
            if any(s[1:] != want[1:] for s in by_index.values()) or rows != want[0]:
                raise ValueError(f'{base}: {len(by_index)} shards with {rows} rows do not form {dest} {want}')
            loaded.add(dest)
            covered_alias_ids.add(id(targets[dest]))
            ngram_report[dest] = {'shards': len(by_index), 'shape': want}
    missing = [n for n,t in parameters.items() if not (n.endswith('.weight') and n[:-7] in quantized)
               and n not in loaded and id(t) not in covered_alias_ids and n not in expert_param_names]
    if missing:
        raise ValueError(f'Missing residual parameters: {missing[:30]}')
    return {'status':'headers_and_mapping_verified', 'model_type':cfg.model_type,
            'records':len(plans), 'moe_expert_layers':len(expert_plans),
            'expert_records':sum(len(g) for g in expert_groups.values()),
            'experts_in_full_precision':sum(len(v) for v in fallback_ids.values()),'hf_quantized_projections':len(quantized),
            'residual_tensors':len(loaded),'mtp_records_skipped':mtp_dropped,
            'ngram_tables_16bit':ngram_report,
            'cpu_resident_params':sorted(ngram_residual.no_placement_names(model)),'plans':plans,
            'note':'Header/layout audit only; CUDA numerical parity and vLLM LoRA support are separate tests.'}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--layer-map')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--text-only', action='store_true', help='Exclude auxiliary CQ records only when absent from the CausalLM skeleton')
    parser.add_argument('--output')
    args = parser.parse_args()
    report = json.dumps(inspect(args.model,args.layer_map,text_only=args.text_only,trust_remote_code=args.trust_remote_code),indent=2)
    if args.output:
        Path(args.output).write_text(report)
    print(report)
