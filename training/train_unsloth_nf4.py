#!/usr/bin/env python3
"""Matched text-only Unsloth NF4 baseline: LoRA (default) or the GCMP adapter.

Both adapters use the same PREQUANTIZED Qwen3.8-27B NF4 checkpoint, data, trainer
and schedule, so `--adapter lora` vs `--adapter gcmp` isolates the adapter.
"""
import argparse
import json
import os
import sys
import time
import statistics

import multi_gpu

# Unsloth runs one GPU per process; with --split-model or torchrun the standard Hugging Face
# loader is used instead (see multi_gpu.use_unsloth). Unsloth must be imported before transformers.
USE_UNSLOTH = multi_gpu.use_unsloth(sys.argv)
if USE_UNSLOTH:
    from unsloth import FastModel  # noqa: E402
else:
    FastModel = None

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

DEFAULT_MODEL = 'unsloth/Qwen3.8-27B-unsloth-bnb-4bit'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def read_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj.get('text'), str):
                raise ValueError(f'{path}:{n}: expected a string text field')
            rows.append({'text': obj['text']})
    if not rows:
        raise ValueError(f'No examples in {path}')
    return Dataset.from_list(rows)


class JsonlLogger(TrainerCallback):
    def __init__(self, output):
        self.path = os.path.join(output, 'nf4_logs.jsonl')
        self.started = None

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record = {'step': state.global_step,
                  'elapsed_seconds': time.perf_counter() - self.started if self.started else None,
                  **logs}
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, default=str) + '\n')



def append_jsonl(path, record):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, default=str) + '\n')


class CountedSFTTrainer(SFTTrainer):
    """Count inputs actually passed to training loss, not prefetched batches."""
    def compute_loss(self, model, inputs, *args, **kwargs):
        if model.training and hasattr(self, 'comparison_counter'):
            ids = inputs.get('input_ids')
            mask = inputs.get('attention_mask')
            labels = inputs.get('labels')
            if ids is not None:
                if mask is not None:
                    nonpad = int(mask.detach().sum().item())
                else:
                    nonpad = int(ids.numel())
                self.comparison_counter['input_tokens'] += int(ids.numel())
                self.comparison_counter['nonpadding_tokens'] += nonpad
                self.comparison_counter['microbatches'] += 1
                if labels is not None:
                    self.comparison_counter['supervised_tokens'] += int(
                        (labels.detach() != -100).sum().item()
                    )
        return super().compute_loss(model, inputs, *args, **kwargs)


class ComparisonLogger(TrainerCallback):
    def __init__(self, output, warmup_steps=10):
        self.output = output
        self.warmup_steps = warmup_steps
        self.counter = dict(input_tokens=0, nonpadding_tokens=0,
                            supervised_tokens=0, microbatches=0)
        self.records = []
        self.started = None
        self.step_started = None
        self.before = None
        self.step_path = os.path.join(output, 'comparison_steps.jsonl')
        self.log_path = os.path.join(output, 'comparison_logs.jsonl')

    def sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_train_begin(self, args, state, control, **kwargs):
        self.sync()
        self.started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_step_begin(self, args, state, control, **kwargs):
        self.sync()
        self.step_started = time.perf_counter()
        self.before = self.counter.copy()

    def on_step_end(self, args, state, control, **kwargs):
        self.sync()
        elapsed = time.perf_counter() - self.step_started
        delta = {k: self.counter[k] - self.before[k] for k in self.counter}
        record = {'step': state.global_step, 'optimizer_step_seconds': elapsed,
                  **delta, 'tokens_per_second': delta['input_tokens'] / elapsed if elapsed else None,
                  'nonpadding_tokens_per_second': delta['nonpadding_tokens'] / elapsed if elapsed else None,
                  'sequences_per_second': (delta['microbatches'] * args.per_device_train_batch_size) / elapsed if elapsed else None}
        if torch.cuda.is_available():
            record['pytorch_allocated_gib'] = torch.cuda.memory_allocated() / 2**30
            record['pytorch_reserved_gib'] = torch.cuda.memory_reserved() / 2**30
        self.records.append(record)
        append_jsonl(self.step_path, record)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.sync()
            append_jsonl(self.log_path, {'step': state.global_step,
                        'elapsed_seconds': time.perf_counter() - self.started if self.started else None,
                        **logs})

    def on_train_end(self, args, state, control, **kwargs):
        self.sync()
        wall = time.perf_counter() - self.started
        steady = [r for r in self.records if r['step'] > self.warmup_steps]
        durations = [r['optimizer_step_seconds'] for r in steady]
        steady_seconds = sum(durations)
        totals = {k: sum(r[k] for r in steady) for k in self.counter}
        peak = {}
        if torch.cuda.is_available():
            peak = {'peak_pytorch_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                    'peak_pytorch_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        benchmark = {'optimizer_steps': state.global_step,
                     'training_wall_seconds': wall,
                     'warmup_steps_excluded': min(self.warmup_steps, len(self.records)),
                     'median_steady_step_seconds': statistics.median(durations) if durations else None,
                     'steady_optimizer_steps_per_second': len(steady) / steady_seconds if steady_seconds else None,
                     **peak,
                     'notes': ['Step timing includes gradient accumulation and Trainer overhead, but excludes evaluation and checkpoint saving performed after on_step_end.',
                               'CUDA synchronized before and after each optimizer step.',
                               'PyTorch memory metrics exclude external CUDA allocations.',
                               'Token counts are measured in training compute_loss, not in a prefetched collator.']}
        summary = {'optimizer_steps': state.global_step, 'training_wall_seconds': wall,
                   'warmup_steps_excluded': min(self.warmup_steps, len(self.records)),
                   'steady_optimizer_step_seconds_total': steady_seconds,
                   'steady_input_tokens': totals['input_tokens'],
                   'steady_nonpadding_tokens': totals['nonpadding_tokens'],
                   'steady_supervised_tokens': totals['supervised_tokens'],
                   'steady_microbatches': totals['microbatches'],
                   'steady_input_tokens_per_second': totals['input_tokens'] / steady_seconds if steady_seconds else None,
                   'steady_nonpadding_tokens_per_second': totals['nonpadding_tokens'] / steady_seconds if steady_seconds else None,
                   'steady_supervised_tokens_per_second': totals['supervised_tokens'] / steady_seconds if steady_seconds else None,
                   'note': 'Token counts use actual compute_loss calls; input_tokens includes padding, supervised_tokens counts labels != -100. Timing excludes eval/checkpoint work.'}
        for name, obj in [('benchmark.json', benchmark), ('comparison_summary.json', summary)]:
            with open(os.path.join(self.output, name), 'w', encoding='utf-8') as f:
                json.dump(obj, f, indent=2)

def allow_quantized_training_with_gcmp():
    """Let HF Trainer accept a quantized base that carries GCMP adapters.

    Trainer refuses to fine-tune a quantized model unless it is a PEFT model.
    GCMP adapters are not PEFT modules, so the check is extended: models with
    trainable GCMP projections pass, everything else is checked as before.
    """
    import transformers.trainer as hf_trainer
    import transformers.trainer_utils as hf_trainer_utils
    import gcmp
    for mod in (hf_trainer, hf_trainer_utils):
        original = getattr(mod, 'validate_quantization_for_training', None)
        if original is None or getattr(original, '_cq_gcmp', False):
            continue

        def validate(model, _original=original):
            if any(p.requires_grad for m in gcmp.gcmp_modules(model).values() for p in m.parameters()):
                return None
            return _original(model)

        validate._cq_gcmp = True
        mod.validate_quantization_for_training = validate


def attach_gcmp(model, tokenizer, a):
    """Freeze the NF4 model and wrap the same target projections with GCMP."""
    import importlib
    from _cq_training_license import require_valid
    require_valid()
    try:
        importlib.import_module(a.kernel_module)
    except ImportError as exc:
        print(f'CQ-GCMP: {a.kernel_module} not importable ({exc}); using the torch implementation')
    import gcmp
    if FastModel is not None:
        from unsloth_compat import configure_checkpointing
        configure_checkpointing('unsloth')  # same smart checkpointing as the CQ trainer
        if hasattr(FastModel, 'for_training'):
            FastModel.for_training(model)
    model.requires_grad_(False)
    import model_presets
    targets = getattr(a, 'targets', None) or TARGETS
    # Language layers only, matching LoRA's finetune_vision_layers=False. Dotted targets
    # (e.g. q_proj.linear) are matched on the full name.
    gcmp.inject_gcmp(model, model_presets.leaf_names(targets), scale=a.gcmp_scale, allow_dense=True,
                     include=model_presets.include_fn(targets))
    model.enable_input_require_grads()
    print(gcmp.trainable_summary(model))
    tok = getattr(tokenizer, 'tokenizer', tokenizer)
    params = list(model.parameters())
    device = next((p.device for p in params if p.device.type == 'cuda'), params[0].device)
    probe = tok('GCMP adapter probe: the quick brown fox.', return_tensors='pt').to(device)
    was_training = model.training
    model.eval()
    gcmp.require_adapter_active(
        model, lambda: model(input_ids=probe['input_ids'], attention_mask=probe['attention_mask']).logits,
        'the Unsloth training forward')
    model.train(was_training)
    allow_quantized_training_with_gcmp()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=DEFAULT_MODEL,
                   help='Prequantized Unsloth bnb NF4 checkpoint; NOT original BF16 or CQ')
    p.add_argument('--train-data', required=True)
    p.add_argument('--eval-data')
    p.add_argument('--output', default='./outputs/unsloth-nf4-r32')
    p.add_argument('--max-steps', type=int, default=500)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-steps', type=int, default=100)
    p.add_argument('--save-steps', type=int, default=100)
    p.add_argument('--benchmark-warmup-steps', type=int, default=10)
    p.add_argument('--adapter', choices=['lora', 'gcmp'], default='lora',
                   help='lora: Unsloth LoRA (r=32 by default, the baseline); gcmp: GCMP adapter on the same NF4 base')
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--lora-rank', type=int, default=32)
    p.add_argument('--lora-alpha', type=int, default=None, help='default: same as --lora-rank')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--gcmp-scale', type=float, default=1.0)
    p.add_argument('--save-dtype', choices=['bf16', 'fp32'], default='bf16',
                   help='GCMP: dtype of the final adapter file (training checkpoints stay fp32)')
    p.add_argument('--kernel-module', default='cq.cq_kernels',
                   help='GCMP only: extension providing my_qlinear::gcmp_* (falls back to torch if absent)')
    p.add_argument('--split-model', action='store_true',
                   help='Spread the model over all visible GPUs (models too big for one GPU); uses '
                        'Hugging Face loading. For data parallel, launch with torchrun instead.')
    p.add_argument('--loader', choices=['auto', 'unsloth', 'hf'], default='auto',
                   help='auto: Unsloth on one GPU, Hugging Face with --split-model or torchrun')
    p.add_argument('--targets', default='auto',
                   help='comma-separated projections (leaf names or dotted suffixes like q_proj.linear); '
                        'auto: the architecture default (see model_presets.py)')
    a = p.parse_args()
    import model_presets
    a.model_type = model_presets.model_type_of(a.model)
    a.targets = model_presets.parse_targets(a.targets, a.model_type)
    print(f'Adapter targets ({a.model_type or "unknown architecture"}): {a.targets}')
    mode = multi_gpu.setup(a.split_model)

    if multi_gpu.is_main():
        os.makedirs(a.output, exist_ok=True)
    train_ds = read_jsonl(a.train_data)
    eval_ds = read_jsonl(a.eval_data) if a.eval_data else None

    # Qwen3.8-27B is a vision-language model, even when training on text only.
    # FastModel, rather than FastLanguageModel, supports Unsloth's VLM path.
    if USE_UNSLOTH:
        extra = {'device_map': multi_gpu.local_device_map()} if mode == 'ddp' else {}
        model, tokenizer = FastModel.from_pretrained(
            model_name=a.model,
            max_seq_length=a.max_length,
            load_in_4bit=True,
            load_in_8bit=False,
            load_in_16bit=False,
            **extra,
        )
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model, tokenizer = multi_gpu.load_hf(a.model, dtype=dtype, mode=mode, nf4=True, max_length=a.max_length)

    # Check the loaded config and actual bnb linear modules, not the repo suffix.
    cfg = getattr(model.config, 'quantization_config', None)
    if cfg is not None:
        cfg = cfg.to_dict() if hasattr(cfg, 'to_dict') else dict(cfg)
        if cfg.get('bnb_4bit_quant_type', '').lower() != 'nf4':
            raise RuntimeError(f'Expected NF4 checkpoint, config says: {cfg}')
    qtypes = set()
    n_bnb = 0
    for module in model.modules():
        if module.__class__.__name__ == 'Linear4bit':
            n_bnb += 1
            qt = getattr(module, 'quant_type', None)
            if qt is None:
                qt = getattr(getattr(module, 'weight', None), 'quant_type', None)
            qtypes.add(qt)
    if not n_bnb or qtypes != {'nf4'}:
        raise RuntimeError(f'Expected NF4 bitsandbytes Linear4bit modules; found {n_bnb}, types={qtypes}')
    print(f'Confirmed {n_bnb} bitsandbytes NF4 Linear4bit modules')

    if a.adapter == 'lora' and not USE_UNSLOTH:
        model = multi_gpu.attach_lora_hf(model, a.targets, rank=a.lora_rank, alpha=a.lora_alpha or a.lora_rank,
                                         quantized=True, seed=a.seed)
    elif a.adapter == 'lora':
        model = FastModel.get_peft_model(
            model,
            r=a.lora_rank,
            lora_alpha=a.lora_alpha or a.lora_rank,
            lora_dropout=0,
            target_modules=a.targets,
            bias='none',
            use_gradient_checkpointing='unsloth',
            random_state=a.seed,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
        )
    else:
        model = attach_gcmp(model, tokenizer, a)

    config = SFTConfig(
        output_dir=a.output,
        dataset_text_field='text',
        max_length=a.max_length,
        packing=False,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=a.batch_size,
        max_steps=a.max_steps,
        learning_rate=a.learning_rate,
        lr_scheduler_type='linear',
        warmup_steps=0,
        weight_decay=0.0,
        optim='adamw_torch',
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=1,
        save_strategy='steps',
        save_steps=a.save_steps,
        save_total_limit=None,
        eval_strategy='steps' if eval_ds is not None else 'no',
        eval_steps=a.eval_steps if eval_ds is not None else None,
        report_to='none',
        seed=a.seed,
        data_seed=a.seed,
        remove_unused_columns=False,
        # LoRA: Unsloth enables its checkpointing inside get_peft_model.
        # GCMP: same smart checkpointing patch (see attach_gcmp) via the Trainer.
        gradient_checkpointing=(a.adapter == 'gcmp' or not USE_UNSLOTH),
        gradient_checkpointing_kwargs={'use_reentrant': False} if (a.adapter == 'gcmp' or not USE_UNSLOTH) else None,
        **multi_gpu.trainer_kwargs(mode),
    )
    multi_gpu.fix_gpu_count(config, mode)
    with open(os.path.join(a.output, 'comparison_config.json') if multi_gpu.is_main() else os.devnull,
              'w', encoding='utf-8') as f:
        lora_fields = ({'rank': a.lora_rank, 'alpha': a.lora_alpha or a.lora_rank, 'dropout': 0} if a.adapter == 'lora'
                       else {'rank': None, 'alpha': None, 'dropout': None, 'gcmp_scale': a.gcmp_scale})
        json.dump({'model': a.model, 'quantization': 'bnb_nf4_prequantized',
                   'adapter': a.adapter, 'targets': a.targets, **lora_fields,
                   'train_data': a.train_data, 'eval_data': a.eval_data,
                   'max_length': a.max_length, 'seed': a.seed,
                   'max_steps': a.max_steps, 'batch_size': a.batch_size, 'grad_accum': a.grad_accum,
                   'learning_rate': a.learning_rate, 'optimizer': 'adamw_torch',
                   'scheduler': 'linear', 'warmup_steps': 0, 'weight_decay': 0.0,
                   'eval_steps': a.eval_steps, 'save_steps': a.save_steps,
                   'benchmark_warmup_steps': a.benchmark_warmup_steps,
                   'gpu_mode': mode, 'processes': multi_gpu.world_size(),
                   'loader': 'unsloth' if USE_UNSLOTH else 'hf'}, f, indent=2)

    logger = ComparisonLogger(a.output, a.benchmark_warmup_steps)
    trainer_class = CountedSFTTrainer
    if a.adapter == 'gcmp':
        import gcmp
        # Checkpoints and the final save hold adapter coefficients only.
        trainer_class = gcmp.adapter_trainer_class(CountedSFTTrainer, base_model=a.model)
    trainer = trainer_class(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        callbacks=[logger] if multi_gpu.is_main() else [],
    )
    trainer.comparison_counter = logger.counter
    trainer.train()
    trainer.save_model(os.path.join(a.output, 'final_adapter'))
    if not multi_gpu.is_main():
        return
    if a.adapter == 'gcmp':     # final file in --save-dtype; checkpoints stay fp32
        gcmp.save_adapter(trainer.model, os.path.join(a.output, 'final_adapter'), a.model,
                          dtype={'bf16': torch.bfloat16, 'fp32': torch.float32}[a.save_dtype])
    tokenizer.save_pretrained(os.path.join(a.output, 'final_adapter'))


if __name__ == '__main__':
    main()
