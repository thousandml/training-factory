#!/usr/bin/env python3
"""CQ-quantize a very large checkpoint one source shard at a time, without ever holding the
whole model on disk (written for Amazon Ergo: 2.2 TB in BF16, ~600 GB in CQ 4-bit).

For each shard of the Hugging Face release, in order:
  1. download it (only this shard),
  2. rename/transpose its tensors to Transformers' layout (as tools/convert_to_bf16.py does),
  3. CQ-quantize the matrices in it into the output folder,
  4. keep the tensors that stay in full precision (embeddings, norms, routers, output layer)
     in a small "residual source" folder,
  5. delete the shard.
Every --merge-every shards, the new CQ records are merged into the output's safetensor shards
(and the .pt records deleted), so disk use stays close to the size of the final CQ model.
At the end the residual is written and, with --repo-id, the model is uploaded.

    python tools/quantize_by_shard.py Amazon-FMR/Ergo-bf16 \\
        --output /workspace/quantized/Ergo-CQ-4bit --work /workspace/ergo_work \\
        --repo-id YOUR_ORG/Ergo-CQ-4bit

Interrupted? Run the same command again: finished shards are skipped, and a shard that was in
progress resumes from its last saved CQ record.
Several GPUs: start one copy per GPU with --gpu-index i --gpu-count n (same --output and
--work); each takes every n-th shard. Then run once more without them to merge and upload.
"""
import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'training'))


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def config_dict(config):
    cfg = config.to_dict()
    cfg.pop('quantization_config', None)
    cfg['torch_dtype'] = cfg['dtype'] = 'bfloat16'
    return cfg


def convert_shard(path, renamings, converters, keys, base_prefix):
    """Tensors of one source shard, renamed/transposed to the Transformers layout."""
    from safetensors import safe_open
    from transformers.core_model_loading import rename_source_key
    transpose = {c.source_patterns[0]: c.operations[0] for c in converters}
    meta_sd = dict.fromkeys(keys, True)
    out, unexpected = {}, []
    with safe_open(path, framework='pt', device='cpu') as f:
        for key in f.keys():
            new, pattern = rename_source_key(key, renamings, converters, base_prefix, meta_sd)
            if new not in keys:
                unexpected.append(key)
                continue
            t = f.get_tensor(key)
            if pattern is not None:
                op = transpose[pattern]
                t = t.transpose(op.dim0, op.dim1)
            if tuple(t.shape) != keys[new]:
                raise SystemExit(f'{key} -> {new}: shape {tuple(t.shape)}, model expects {keys[new]}')
            if t.is_floating_point() and t.dtype != torch.float32:
                t = t.to(torch.bfloat16)
            out[new] = t.contiguous()
    return out, unexpected


def quantize_folder(folder, output, device, verbose):
    """Run the CQ quantizer on one converted shard; return the source tensors it covered."""
    from transformers import AutoConfig
    from lib.utils.cq_quantizer import CQModelWrapper

    class Shell(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config

    cfg = AutoConfig.from_pretrained(folder)
    wrapper = CQModelWrapper(Shell(cfg))
    try:
        stats, _ = wrapper.quantize_model_layer_by_layer(
            model_name=folder, exclude_patterns=None, verbose=verbose, device=device,
            save_path=output, save_incremental=True, native_vllm_layout=True)
    except RuntimeError as exc:
        if 'No quantization targets' not in str(exc):
            raise
        return {'quantized_targets': 0, 'rejected': [], 'sparse': {}}, set()   # e.g. only embeddings: all kept as is
    # Matrices the quantizer rejected (error above its limit) have no record; their source
    # tensors stay in full precision. A tensor counts as covered only if every record made from
    # it was saved; a partly covered expert tensor is kept whole here, and the final build
    # stores just its missing experts as full-precision fallbacks.
    targets = list(getattr(wrapper, 'last_targets', []))
    saved = {t.target_name for t in targets if record_saved(output, t.target_name)}
    rejected = [t.target_name for t in targets if t.target_name not in saved]
    by_source = {}
    for t in targets:
        for k in t.all_source_keys():
            by_source.setdefault(k, []).append(t.target_name in saved)
    covered = {k for k, ok in by_source.items() if all(ok)}
    # Partly covered expert tensors: which experts have no record (kept in full precision).
    sparse = {}
    for t in targets:
        m = EXPERT_RE.search(t.target_name)
        if t.target_name in saved or not m:
            continue
        for k in t.all_source_keys():
            if not all(by_source[k]) and any(by_source[k]):
                sparse.setdefault(k, set()).add(int(m.group(1)))
    by_threshold = getattr(wrapper, 'threshold_rejected', {})
    failed = [r for r in rejected if r not in by_threshold]
    if failed:   # errors other than the quality limit: retry the shard rather than keep them dense
        raise RuntimeError(f'{len(failed)} matrices failed to quantize in {folder} (e.g. {failed[:3]}); '
                           'see the log above')
    stats = dict(stats, rejected=rejected, sparse=sparse)
    return stats, covered


_MERGED = {}
EXPERT_RE = re.compile(r'\.expert_(\d{4})$')


def sparse_entries(key, tensor, experts):
    """A partly quantized [E, ...] expert tensor as the build expects it in the residual source:
    a zero-size placeholder under the original key plus one full-precision tensor per expert
    that has no CQ record (`<key>.expert_####.weight`). Keeps ~1/256 of the tensor per expert
    instead of the whole tensor."""
    out = {key: torch.empty(0, dtype=torch.uint8)}
    for e in sorted(experts):
        out[f'{key}.expert_{e:04d}.weight'] = tensor[e].contiguous().clone()
    return out


def compact_residual(residual_src, output):
    """Rewrite residual-source parts that hold whole partly quantized expert tensors (written
    before sparse storage) so they keep only the experts without a CQ record."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    freed = 0
    for part in sorted(os.listdir(residual_src)):
        if not part.endswith('.safetensors'):
            continue
        path = os.path.join(residual_src, part)
        with safe_open(path, framework='pt', device='cpu') as f:
            keys = list(f.keys())
            plan = {}
            for k in keys:
                shape = f.get_slice(k).get_shape()
                if len(shape) != 3:
                    continue
                base = k[:-7] if k.endswith('.weight') else k
                missing = {e for e in range(shape[0]) if not record_saved(output, f'{base}.expert_{e:04d}')}
                if 0 < len(missing) < shape[0]:
                    plan[k] = missing
            if not plan:
                continue
            state = {}
            for k in keys:
                t = f.get_tensor(k)
                if k in plan:
                    kept = sparse_entries(k, t, plan[k])
                    freed += t.numel() * t.element_size() - sum(v.numel() * v.element_size() for v in kept.values())
                    state.update(kept)
                else:
                    state[k] = t
        tmp = path + '.tmp'
        save_file(state, tmp, metadata={'format': 'pt'})
        os.replace(tmp, path)
        n = sum(len(v) for v in plan.values())
        log(f'compacted {part}: {len(plan)} expert tensors -> {n} full-precision experts')
        del state
        gc.collect()
    log(f'compaction done; about {freed / 1e9:.0f} GB of whole expert tensors replaced')


def record_saved(output, name):
    """True if a CQ record exists on disk (.pt, or already merged into cq_shards.json)."""
    if os.path.isfile(os.path.join(output, 'quantization_data', name.replace('.', '_').replace('/', '_') + '.pt')):
        return True
    merged = os.path.join(output, 'cq_shards.json')
    if os.path.isfile(merged):
        mtime = os.path.getmtime(merged)
        if _MERGED.get('mtime') != mtime:
            _MERGED.update(mtime=mtime, layers=set(json.load(open(merged))['layers']))
        return name in _MERGED['layers']
    return False


def expected_records(keys):
    """Every CQ record name this checkpoint can produce (2-D weights and one per expert)."""
    names = []
    for key, shape in keys.items():
        base = key[:-7] if key.endswith('.weight') else key
        if len(shape) == 2:
            names.append(base)
        elif len(shape) == 3:
            names.extend(f'{base}.expert_{e:04d}' for e in range(int(shape[0])))
    return names


def rebuild_layers_index(output, keys):
    """Write quantization_data/_layers.json from the records actually on disk (.pt files and
    records already merged into cq_shards.json). Returns (records, unknown .pt files)."""
    qdir = os.path.join(output, 'quantization_data')
    by_file = {n.replace('.', '_').replace('/', '_'): n for n in expected_records(keys)}
    names, unknown = [], []
    merged = os.path.join(output, 'cq_shards.json')
    if os.path.isfile(merged):
        names.extend(json.load(open(merged))['layers'])
    for f in sorted(os.listdir(qdir)) if os.path.isdir(qdir) else []:
        if f.endswith('.pt'):
            name = by_file.get(f[:-3])
            (names.append(name) if name else unknown.append(f))
    names = list(dict.fromkeys(names))
    os.makedirs(qdir, exist_ok=True)
    tmp = os.path.join(qdir, f'_layers.json.{os.getpid()}.tmp')
    with open(tmp, 'w') as fh:
        json.dump(names, fh, indent=2)
    os.replace(tmp, os.path.join(qdir, '_layers.json'))
    return names, unknown


def redo_shards(path, index_path, files, renamings, converters, keys, base_prefix, progress):
    """Clear the 'done' marker of every source shard that holds one of the listed records."""
    from transformers.core_model_loading import rename_source_key
    wanted = set()
    for line in open(path):
        for tok in line.split():
            if tok.startswith('model.') or tok.startswith('lm_head'):
                base = tok.split('.expert_')[0]
                wanted.add(base)
    weight_map = json.load(open(index_path))['weight_map'] if os.path.isfile(index_path) else {}
    meta_sd = dict.fromkeys(keys, True)
    shard_of = {}
    for key, fname in weight_map.items():
        new, _ = rename_source_key(key, renamings, converters, base_prefix, meta_sd)
        shard_of[new[:-7] if new.endswith('.weight') else new] = fname
    missing = sorted(w for w in wanted if w not in shard_of)
    if missing:
        raise SystemExit(f'{len(missing)} records not found in this checkpoint, e.g. {missing[:3]}')
    redo = sorted({files.index(shard_of[w]) for w in wanted})
    for i in redo:
        marker = os.path.join(progress, f'{i:05d}.done')
        if os.path.exists(marker):
            os.remove(marker)
    log(f'--redo-records: {len(wanted)} tensors in {len(redo)} source shards will be processed again')


def merge(output, residual_src, repo_id, final=False, upload=False):
    cmd = [sys.executable, os.path.join(ROOT, 'build_convert_upload.py'), '--model', residual_src,
           '--quantized-model-dir', output, '--repo-id', repo_id]
    if not final:
        cmd += ['--skip-residual']
    if not upload:
        cmd += ['--no-upload']
    log('merge: ' + ' '.join(cmd[2:]))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('model', help='Hugging Face id (shards are downloaded one at a time) or local folder')
    p.add_argument('--output', required=True, help='CQ model folder')
    p.add_argument('--work', required=True, help='scratch folder: current shard, residual source, progress')
    p.add_argument('--repo-id', help='upload here when done (owner/name); without it the model stays local')
    p.add_argument('--merge-every', type=int, default=4, help='merge CQ records into shards every N source shards')
    p.add_argument('--device', default='cuda')
    p.add_argument('--gpu-index', type=int, default=0)
    p.add_argument('--gpu-count', type=int, default=1)
    p.add_argument('--keep-download', action='store_true', help='keep downloaded source shards')
    p.add_argument('--verbose', action='store_true', help='per-matrix quantizer logging')
    p.add_argument('--redo-records', help='file listing CQ record names (one per line, extra columns '
                   'ignored): mark the source shards holding them as not done, then exit. Run again '
                   'without it to redo those shards (records already saved are kept)')
    p.add_argument('--compact-residual', action='store_true',
                   help='rewrite residual-source parts so partly quantized expert tensors keep only '
                        'their unquantized experts (run once, with no other copy running), then exit')
    a = p.parse_args()

    import convert_to_bf16 as conv
    from safetensors.torch import save_file
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(a.model)
    model_type = getattr(config, 'model_type', '')
    plan = conv.stream_plan(a.model, config, model_type, False)
    if plan is None:
        raise SystemExit(f'{model_type}: this checkpoint cannot be converted tensor by tensor; '
                         'use tools/convert_to_bf16.py and quantize-model instead')
    renamings, converters, keys, base_prefix = plan

    os.makedirs(a.output, exist_ok=True)
    work = os.path.abspath(a.work)
    residual_src = os.path.join(work, 'residual-source')
    progress = os.path.join(work, 'progress')
    os.makedirs(residual_src, exist_ok=True)
    os.makedirs(progress, exist_ok=True)
    source = conv._ShardSource(a.model, work, a.keep_download)
    index_path = os.path.join(source.meta, 'model.safetensors.index.json')
    files = (sorted(set(json.load(open(index_path))['weight_map'].values())) if os.path.isfile(index_path)
             else ['model.safetensors'])
    repo_id = a.repo_id or f'local/{os.path.basename(os.path.abspath(a.output))}'
    sharded = a.gpu_count > 1
    if sharded:
        os.environ['CQ_SKIP_INDEX'] = '1'   # the processes share one folder; the index is rebuilt at the end
        os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', str(a.gpu_index))
    if a.compact_residual:
        compact_residual(residual_src, a.output)
        return
    if a.redo_records:
        # Only marks the shards; run again without --redo-records (one or several GPUs) to do them.
        redo_shards(a.redo_records, index_path, files, renamings, converters, keys, base_prefix, progress)
        return
    # Several processes share the pending shards: each claims a shard with an atomic mkdir, so a
    # GPU that finishes early takes over shards another one has not started. Starting with this
    # process's own share keeps the processes apart at first.
    order = sorted(range(len(files)), key=lambda i: (i % a.gpu_count != a.gpu_index, i)) if sharded \
        else list(range(len(files)))
    mine = [(i, files[i]) for i in order]
    pending = sum(not os.path.exists(os.path.join(progress, f'{i:05d}.done')) for i, _ in mine)
    log(f'{model_type}: {len(files)} source shards, {pending} still to do')

    since_merge = 0
    for i, name in mine:
        marker = os.path.join(progress, f'{i:05d}.done')
        if os.path.exists(marker):
            continue
        if sharded:
            claim = os.path.join(progress, f'{i:05d}.claim')
            try:
                os.mkdir(claim)
            except FileExistsError:
                continue   # another process has it (or crashed on it: clear *.claim before relaunching)
        started = time.time()
        log(f'[{i + 1}/{len(files)}] {name}: download')
        tensors, unexpected = convert_shard(source.path(name), renamings, converters, keys, base_prefix)
        cur = os.path.join(work, f'shard-{i:05d}')
        shutil.rmtree(cur, ignore_errors=True)
        os.makedirs(cur)
        save_file(tensors, os.path.join(cur, 'model.safetensors'), metadata={'format': 'pt'})
        with open(os.path.join(cur, 'model.safetensors.index.json'), 'w') as f:
            json.dump({'metadata': {}, 'weight_map': dict.fromkeys(tensors, 'model.safetensors')}, f)
        with open(os.path.join(cur, 'config.json'), 'w') as f:
            json.dump(config_dict(config), f, indent=2)
        n_tensors = len(tensors)
        del tensors   # the quantizer reads the saved file; do not hold the shard in RAM meanwhile
        source.done(name)
        gc.collect()
        log(f'[{i + 1}/{len(files)}] {n_tensors} tensors converted'
            + (f' ({len(unexpected)} unused skipped)' if unexpected else '') + '; quantizing')
        stats, covered = quantize_folder(cur, a.output, a.device, a.verbose)
        from safetensors import safe_open
        sparse = stats.get('sparse', {})
        with safe_open(os.path.join(cur, 'model.safetensors'), framework='pt', device='cpu') as f:
            keep = {}
            for k in f.keys():
                if k in covered:
                    continue
                if k in sparse:
                    keep.update(sparse_entries(k, f.get_tensor(k), sparse[k]))
                else:
                    keep[k] = f.get_tensor(k)
        if keep:
            save_file(keep, os.path.join(residual_src, f'part-{i:05d}.safetensors'), metadata={'format': 'pt'})
        del keep
        gc.collect()
        shutil.rmtree(cur, ignore_errors=True)
        if stats.get('rejected'):
            log(f'[{i + 1}/{len(files)}] {len(stats["rejected"])} matrices above the quantizer error limit '
                'stay in full precision')
            with open(os.path.join(work, 'full_precision.txt'), 'a') as f:
                f.write(''.join(f'{r}\n' for r in stats['rejected']))
        with open(marker, 'w') as f:
            json.dump({'shard': name, 'seconds': round(time.time() - started),
                       'quantized': stats.get('quantized_targets'), 'resumed': stats.get('resumed_targets')}, f)
        if sharded:
            shutil.rmtree(os.path.join(progress, f'{i:05d}.claim'), ignore_errors=True)
        log(f'[{i + 1}/{len(files)}] done in {(time.time() - started) / 60:.1f} min '
            f'({stats.get("quantized_targets")} new CQ records)')
        since_merge += 1
        if not sharded and since_merge >= a.merge_every:
            rebuild_layers_index(a.output, keys)
            merge(a.output, residual_src, repo_id)
            since_merge = 0

    remaining = [n for i, n in enumerate(files) if not os.path.exists(os.path.join(progress, f'{i:05d}.done'))]
    if remaining:
        log(f'{len(remaining)} source shards still to do (other processes?); run again without '
            '--gpu-index/--gpu-count once they finish to merge and upload')
        return
    # Residual source: the full-precision tensors with an index, config and tokenizer files.
    weight_map = {}
    from safetensors import safe_open
    for part in sorted(os.listdir(residual_src)):
        if part.endswith('.safetensors'):
            with safe_open(os.path.join(residual_src, part), framework='pt', device='cpu') as f:
                weight_map.update(dict.fromkeys(f.keys(), part))
    with open(os.path.join(residual_src, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'metadata': {}, 'weight_map': weight_map}, f, indent=2)
    with open(os.path.join(residual_src, 'config.json'), 'w') as f:
        json.dump(config_dict(config), f, indent=2)
    for extra in os.listdir(source.meta):
        if extra.endswith(('.jinja', '.model', '.txt')) or extra in (
                'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                'chat_template.json'):
            shutil.copy(os.path.join(source.meta, extra), residual_src)
    log(f'all shards quantized; residual source has {len(weight_map)} full-precision tensors')
    names, unknown = rebuild_layers_index(a.output, keys)
    log(f'CQ records on disk: {len(names)}' + (f'; {len(unknown)} unrecognized .pt files, e.g. {unknown[:3]}' if unknown else ''))
    if unknown:
        raise SystemExit('unrecognized CQ record files; not merging')
    merge(a.output, residual_src, repo_id, final=True, upload=bool(a.repo_id))
    log(f'finished: {a.output}' + (f' uploaded to {a.repo_id}' if a.repo_id else ''))


if __name__ == '__main__':
    main()
