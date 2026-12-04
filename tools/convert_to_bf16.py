#!/usr/bin/env python3
"""Convert a checkpoint to a plain BF16 Hugging Face checkpoint for CQ quantization and training.

Needed for models that ship only in low-precision formats, such as Inkling 2 Mini (NVFP4 and
MXFP8 experts). Transformers dequantizes them while loading; this saves the result in BF16
with Transformers' own tensor names, so the CQ quantizer and the trainers read it directly.

    python tools/convert_to_bf16.py thinkingmachines/Inkling-2-Mini ./models/Inkling-2-Mini-bf16

Two ways to convert, chosen automatically:
- streaming, one tensor at a time, when the checkpoint only needs renames and transposes (Amazon
  Ergo's BF16 release: 2.2 TB, so it cannot be loaded whole). Memory: one source shard.
- full load, when tensors have to be decoded together (Inkling 2 Mini's NVFP4/MXFP8 experts).
  Loading happens on CPU by default (about 2 bytes per parameter of RAM: ~55 GB for Inkling 2
  Mini). Use --device-map auto to load onto GPUs instead.
"""
import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'training'))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('model', help='Hugging Face id or local folder')
    p.add_argument('output', help='output folder')
    p.add_argument('--device-map', default='cpu', help="'cpu' (default) or 'auto'")
    p.add_argument('--max-shard-size', default='5GB')
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--mode', choices=['auto', 'stream', 'load'], default='auto')
    p.add_argument('--keep-download', action='store_true',
                   help='streaming from the Hub: keep each downloaded source shard (default: delete it '
                        'once converted, so only one source shard is on disk at a time)')
    a = p.parse_args()

    import model_presets
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    model_type = getattr(config, 'model_type', '')
    if a.mode != 'load':
        plan = stream_plan(a.model, config, model_type, a.trust_remote_code)
        if plan is not None:
            return stream_convert(a, config, model_type, *plan)
        if a.mode == 'stream':
            raise SystemExit('this checkpoint needs tensors decoded together; use --mode load')
    errors, model = [], None
    for cls in model_presets.loader_classes(model_type):
        try:
            model = cls.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device_map,
                                        trust_remote_code=a.trust_remote_code)
            break
        except (ValueError, KeyError) as exc:
            errors.append(f'{cls.__name__}: {exc}')
    if model is None:
        raise SystemExit('could not load the model:\n' + '\n'.join(errors))
    model = model.to(torch.bfloat16)
    odd = sorted({str(t.dtype) for t in model.state_dict().values()
                  if t.is_floating_point() and t.dtype not in (torch.bfloat16, torch.float32)})
    if odd:
        raise SystemExit(f'the loaded model still has {odd} tensors; this Transformers version does not '
                         'dequantize this checkpoint')
    if getattr(model.config, 'quantization_config', None) is not None:
        del model.config.quantization_config
    os.makedirs(a.output, exist_ok=True)
    # Transformers' own names (not the original export layout), so loading needs no conversion.
    model.save_pretrained(a.output, max_shard_size=a.max_shard_size, save_original_format=False)
    for loader in ('AutoProcessor', 'AutoTokenizer'):
        try:
            import transformers
            getattr(transformers, loader).from_pretrained(a.model, trust_remote_code=a.trust_remote_code) \
                .save_pretrained(a.output)
            break
        except Exception as exc:  # text-only models have no processor
            print(f'{loader}: {exc}')
    if os.path.isdir(a.model):
        for extra in ('chat_template.jinja', 'generation_config.json'):
            src = os.path.join(a.model, extra)
            if os.path.isfile(src) and not os.path.exists(os.path.join(a.output, extra)):
                shutil.copy(src, a.output)
    n = sum(t.numel() for t in model.state_dict().values())
    with open(os.path.join(a.output, 'conversion.json'), 'w') as f:
        json.dump({'source': a.model, 'model_type': model_type, 'dtype': 'bfloat16',
                   'parameters': n, 'tensor_names': 'transformers'}, f, indent=2)
    print(f'saved {n / 1e9:.2f}B parameters in BF16 to {a.output}')


def _local_folder(model, weights=True):
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    patterns = ['*.json', '*.jinja', '*.model', '*.txt'] + (['*.safetensors'] if weights else [])
    return snapshot_download(model, allow_patterns=patterns)


class _ShardSource:
    """Source shards from a local folder, or (for a Hub id) downloaded one at a time into
    <output>/.download and deleted after conversion, so the source never needs its full size
    on disk (Ergo: 2.2 TB)."""

    def __init__(self, model, output, keep):
        self.model, self.keep = model, keep
        self.local = os.path.isdir(model)
        self.meta = _local_folder(model, weights=False)   # config, tokenizer, index
        self.cache = os.path.join(output, '.download')

    def path(self, name):
        if self.local:
            return os.path.join(self.model, name)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.model, name, local_dir=self.cache)

    def done(self, name):
        if not self.local and not self.keep:
            p = os.path.join(self.cache, name)
            if os.path.exists(p):
                os.remove(p)


def stream_plan(model, config, model_type, trust_remote_code):
    """(renamings, converters, meta keys) if every transform is a rename or a single-tensor
    transpose; None otherwise."""
    import model_presets
    from accelerate import init_empty_weights
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming
    meta = None
    for cls in model_presets.loader_classes(model_type):
        try:
            with init_empty_weights():
                meta = cls.from_config(config, trust_remote_code=trust_remote_code)
            break
        except (ValueError, KeyError):
            continue
    if meta is None:
        return None
    transforms = get_model_conversion_mapping(meta)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    for c in converters:
        ops = list(getattr(c, 'operations', []))
        if len(c.source_patterns) != 1 or len(ops) != 1 or not isinstance(ops[0], Transpose):
            return None
    keys = {k: tuple(v.shape) for k, v in meta.state_dict().items()}
    return renamings, converters, keys, meta.base_model_prefix


def stream_convert(a, config, model_type, renamings, converters, keys, base_prefix):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.core_model_loading import rename_source_key
    source = _ShardSource(a.model, a.output, a.keep_download)
    src = source.meta
    index_path = os.path.join(src, 'model.safetensors.index.json')
    files = (sorted(set(json.load(open(index_path))['weight_map'].values())) if os.path.isfile(index_path)
             else ['model.safetensors'])
    transpose = {c.source_patterns[0]: c.operations[0] for c in converters}
    meta_sd = dict.fromkeys(keys, True)
    os.makedirs(a.output, exist_ok=True)
    weight_map, done, unexpected = {}, set(), []
    for i, name in enumerate(files):
        shard = f'model-{i + 1:05d}-of-{len(files):05d}.safetensors'
        if os.path.isfile(os.path.join(a.output, shard + '.done')):   # resume after an interruption
            with safe_open(os.path.join(a.output, shard), framework='pt', device='cpu') as f:
                names = list(f.keys())
            weight_map.update(dict.fromkeys(names, shard))
            done.update(names)
            source.done(name)
            print(f'[{i + 1}/{len(files)}] {name}: already converted', flush=True)
            continue
        out = {}
        with safe_open(source.path(name), framework='pt', device='cpu') as f:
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
        save_file(out, os.path.join(a.output, shard), metadata={'format': 'pt'})
        open(os.path.join(a.output, shard + '.done'), 'w').close()
        source.done(name)
        weight_map.update(dict.fromkeys(out, shard))
        done.update(out)
        print(f'[{i + 1}/{len(files)}] {name}: {len(out)} tensors', flush=True)
        del out
    missing = sorted(set(keys) - done)
    # Tied or non-persistent entries may legitimately be absent from a checkpoint.
    tied = {k for k in missing if k.endswith('lm_head.weight') and getattr(config, 'tie_word_embeddings', False)}
    missing = [k for k in missing if k not in tied and not k.endswith('e_score_correction_bias')]
    if unexpected:
        print(f'skipped {len(unexpected)} tensors the model does not use, e.g. {unexpected[:5]}')
    if missing:
        raise SystemExit(f'{len(missing)} model tensors missing from the checkpoint, e.g. {missing[:5]}')
    with open(os.path.join(a.output, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'metadata': {}, 'weight_map': weight_map}, f, indent=2)
    cfg = config.to_dict()
    cfg.pop('quantization_config', None)
    cfg['torch_dtype'] = cfg['dtype'] = 'bfloat16'
    with open(os.path.join(a.output, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
    for extra in os.listdir(src):
        if extra.endswith(('.jinja', '.model', '.txt')) or extra in (
                'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                'special_tokens_map.json', 'chat_template.json', 'processor_config.json',
                'preprocessor_config.json'):
            shutil.copy(os.path.join(src, extra), a.output)
    for name in os.listdir(a.output):
        if name.endswith('.safetensors.done'):
            os.remove(os.path.join(a.output, name))
    if not source.local and not a.keep_download:
        shutil.rmtree(source.cache, ignore_errors=True)
    with open(os.path.join(a.output, 'conversion.json'), 'w') as f:
        json.dump({'source': a.model, 'model_type': model_type, 'dtype': 'bfloat16', 'mode': 'stream',
                   'tensors': len(done), 'tensor_names': 'transformers'}, f, indent=2)
    print(f'saved {len(done)} tensors in BF16 to {a.output}')


if __name__ == '__main__':
    main()
