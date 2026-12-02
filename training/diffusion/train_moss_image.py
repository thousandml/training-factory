#!/usr/bin/env python3
"""Train a GCMP or LoRA adapter on MOSS-Image with DiffSynth-Studio.

Both adapters use DiffSynth's MOSS-Image data pipeline, flow-matching loss and
training loop, on the same layers, so the only difference is the adapter.

  # GCMP
  accelerate launch training/diffusion/train_moss_image.py --adapter gcmp \
      --dataset_base_path data/mydata --dataset_metadata_path data/mydata/metadata.csv \
      --output_path adapters/moss-gcmp --num_epochs 5 --learning_rate 1e-4 \
      --use_gradient_checkpointing

  # LoRA baseline on the same layers
  accelerate launch training/diffusion/train_moss_image.py --adapter lora --lora_rank 32 ...

metadata.csv has columns `image` (path relative to dataset_base_path) and `prompt`.
All DiffSynth training flags work (see --help).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import moss_gcmp  # noqa: E402  (first: it sets the attention backend before diffsynth loads)
import accelerate  # noqa: E402
import torch  # noqa: E402
from diffsynth.core import ModelConfig, UnifiedDataset  # noqa: E402
from diffsynth.diffusion import (DiffusionTrainingModule, FlowMatchSFTLoss, ModelLogger,  # noqa: E402
                                 add_general_config, add_image_size_config, launch_training_task)
from diffsynth.pipelines.moss_image import MOSSImagePipeline  # noqa: E402


class MOSSImageAdapterModule(DiffusionTrainingModule):
    """DiffSynth's MOSS-Image training module with a GCMP or LoRA adapter on the DiT."""

    def __init__(self, a, device):
        super().__init__()
        cfgs = self.parse_model_configs(a.model_paths, a.model_id_with_origin_paths,
                                        fp8_models=a.fp8_models, offload_models=a.offload_models,
                                        quant_options=a.quant_options, device=device)
        if not cfgs:
            cfgs = moss_gcmp.model_configs(a.model_id)
        tok = moss_gcmp.tokenizer_config(a.model_id) if a.tokenizer_path is None else ModelConfig(a.tokenizer_path)
        self.pipe = MOSSImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                                      model_configs=cfgs, tokenizer_config=tok)
        # The DiT is the model that needs gradients for both adapters.
        self.pipe = self.split_pipeline_units(a.task, self.pipe, None, 'dit')

        if a.adapter == 'lora':
            targets = ','.join(moss_gcmp.lora_target_names(self.pipe.dit, a.adapter_scope))
            self.switch_pipe_to_training_mode(self.pipe, None, 'dit', targets, a.lora_rank, a.lora_checkpoint,
                                              task=a.task)
        else:
            self.switch_pipe_to_training_mode(self.pipe, None, None, task=a.task)  # freezes everything
            if not a.task.endswith(':data_process'):
                moss_gcmp.attach_gcmp(self.pipe.dit, scale=a.gcmp_scale, scope=a.adapter_scope,
                                      kernel_module=a.kernel_module)
                if a.gcmp_checkpoint:
                    import gcmp
                    gcmp.load_adapter(self.pipe.dit, a.gcmp_checkpoint)
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'{a.adapter}: {n:,} trainable parameters')
        self.n_trainable = n

        self.use_gradient_checkpointing = a.use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = a.use_gradient_checkpointing_offload
        self.extra_inputs = a.extra_inputs.split(',') if a.extra_inputs else []
        self.task = a.task

    def get_pipeline_inputs(self, data):
        inputs_posi = {'prompt': data['prompt']}
        inputs_nega = {'negative_prompt': '', 'skip_layers': (22,)}
        inputs_shared = {
            'input_image': data['image'],
            'height': data['image'].size[1], 'width': data['image'].size[0],
            'cfg_scale': 1, 'rand_device': self.pipe.device,
            'use_gradient_checkpointing': self.use_gradient_checkpointing,
            'use_gradient_checkpointing_offload': self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def prepare(self, data):
        inputs = self.transfer_data_to_device(self.get_pipeline_inputs(data), self.pipe.device,
                                              self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        # The VAE encodes in fp32 for quality; the DiT trains in the pipeline dtype (bf16).
        shared = inputs[0]
        for key in ('input_latents', 'prompt_embeds'):
            if torch.is_tensor(shared.get(key)) and shared[key].is_floating_point():
                shared[key] = shared[key].to(self.pipe.torch_dtype)
        return inputs

    def forward(self, data, inputs=None):
        inputs = self.prepare(data) if inputs is None else inputs
        if self.task.endswith(':data_process'):
            return inputs
        shared, posi, _ = inputs
        return FlowMatchSFTLoss(self.pipe, **shared, **posi)


class GCMPLogger(ModelLogger):
    """Saves GCMP checkpoints in the GCMP adapter format (one folder each)."""

    def __init__(self, output_path, base_model, save_dtype, **kw):
        super().__init__(output_path, **kw)
        self.base_model, self.save_dtype = base_model, save_dtype

    def save_model(self, accelerator, model, file_name):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            out = os.path.join(self.output_path, file_name.replace('.safetensors', ''))
            moss_gcmp.save_gcmp(accelerator.unwrap_model(model).pipe.dit, out, self.base_model, self.save_dtype)
            print(f'GCMP adapter saved to {out}')


@torch.no_grad()
def eval_flow_loss(module, dataset, n_timesteps=8, seed=1234):
    """Held-out flow-matching loss at fixed timesteps and fixed noise (same for every adapter)."""
    module.eval()
    pipe = module.pipe
    ts = pipe.scheduler.timesteps
    idx = torch.linspace(0, len(ts) - 1, n_timesteps).round().long()
    total, count = 0.0, 0
    for i in range(len(dataset)):
        shared, posi, _ = module.prepare(dataset[i])
        lat = shared['input_latents']
        g = torch.Generator(device='cpu').manual_seed(seed + i)
        for j in idx.tolist():
            t = ts[j:j + 1].to(dtype=pipe.torch_dtype, device=pipe.device)
            noise = torch.randn(lat.shape, generator=g).to(lat.device, lat.dtype)
            shared['latents'] = pipe.scheduler.add_noise(lat, noise, t)
            target = pipe.scheduler.training_target(lat, noise, t)
            pred = pipe.model_fn(dit=pipe.dit, **shared, **posi, timestep=t)
            total += torch.nn.functional.mse_loss(pred.float(), target.float()).item()
            count += 1
    return total / max(count, 1)


def build_dataset(a, base, meta, repeat):
    return UnifiedDataset(
        base_path=base, metadata_path=meta, repeat=repeat,
        data_file_keys=a.data_file_keys.split(','),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=base, max_pixels=a.max_pixels, min_pixels=a.min_pixels,
            height=a.height, width=a.width, height_division_factor=16, width_division_factor=16))


def check_dataset_safety(base, meta):
    """Refuse training on sexual, nude, suggestive, violent or illegal images or captions
    (ThousandML license, "Acceptable Use"). See training/gcmp_safety.py."""
    import csv
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import gcmp_safety
    images, texts = [], []
    if str(meta).endswith('.csv'):
        with open(meta, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
    else:
        with open(meta, encoding='utf-8') as f:
            rows = [json.loads(l) for l in f if l.strip()] if str(meta).endswith('.jsonl') else json.load(f)
    for r in rows:
        for k, v in r.items():
            if not isinstance(v, str):
                continue
            path = os.path.join(base, v)
            if k in ('image', 'images', 'edit_image', 'control_image') and os.path.isfile(path):
                images.append(path)
            elif k in ('prompt', 'text', 'caption', 'negative_prompt'):
                texts.append(v)
    gcmp_safety.require_safe(images=images, texts=texts, names=[os.path.relpath(p, base) for p in images],
                             source=f'dataset {meta}')


def parser():
    import argparse
    p = argparse.ArgumentParser(description='GCMP / LoRA training for MOSS-Image.')
    p = add_general_config(p)
    p = add_image_size_config(p)
    p.add_argument('--adapter', choices=['gcmp', 'lora'], required=True)
    p.add_argument('--model_id', default='openmoss/MOSS-Image-Base',
                   help='used when --model_paths/--model_id_with_origin_paths are not given; '
                        'set DIFFSYNTH_DOWNLOAD_SOURCE=huggingface to download from Hugging Face')
    p.add_argument('--tokenizer_path', default=None)
    p.add_argument('--adapter_scope', choices=list(moss_gcmp.SCOPES), default='all',
                   help='all = DiT blocks + text refiner (DiffSynth default LoRA layers); blocks = DiT blocks only')
    p.add_argument('--gcmp_scale', type=float, default=1.0)
    p.add_argument('--gcmp_checkpoint', default=None, help='resume GCMP coefficients from an adapter folder')
    p.add_argument('--kernel_module', default='cq.cq_kernels')
    p.add_argument('--save_dtype', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--eval_base_path', default=None, help='held-out images for a fixed-noise loss after training')
    p.add_argument('--eval_metadata_path', default=None)
    p.add_argument('--eval_timesteps', type=int, default=8)
    p.set_defaults(remove_prefix_in_ckpt='pipe.dit.')
    return p


def main():
    a = parser().parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=a.find_unused_parameters)])
    check_dataset_safety(a.dataset_base_path, a.dataset_metadata_path)
    dataset = build_dataset(a, a.dataset_base_path, a.dataset_metadata_path, a.dataset_repeat)
    module = MOSSImageAdapterModule(a, 'cpu' if a.enable_model_cpu_offload else accelerator.device)
    log_kw = dict(remove_prefix_in_ckpt=a.remove_prefix_in_ckpt, enable_tensorboard_log=a.enable_tensorboard_log,
                  enable_csv_log=a.enable_csv_log, enable_wandb_log=a.enable_wandb_log, wandb_project=a.wandb_project)
    logger = (GCMPLogger(a.output_path, a.model_id, a.save_dtype, **log_kw) if a.adapter == 'gcmp'
              else ModelLogger(a.output_path, **log_kw))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    launch_training_task(accelerator, dataset, module, logger, args=a)
    elapsed = time.time() - t0

    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(module)
        files = list(Path(a.output_path).glob('epoch-*')) + list(Path(a.output_path).glob('step-*'))
        last = max(files, key=lambda f: f.stat().st_mtime) if files else None
        summary = {
            'adapter': a.adapter, 'model_id': a.model_id, 'adapter_scope': a.adapter_scope,
            'lora_rank': a.lora_rank if a.adapter == 'lora' else None,
            'trainable_params': unwrapped.n_trainable,
            'train_seconds': round(elapsed, 1),
            'steps': logger.num_steps,
            'seconds_per_step': round(elapsed / max(logger.num_steps, 1), 3),
            'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            'final_adapter': str(last) if last else None,
            'adapter_size_mb': round(moss_gcmp.file_size_mb(last), 2) if last else None,
        }
        if a.eval_metadata_path:
            eval_ds = build_dataset(a, a.eval_base_path or a.dataset_base_path, a.eval_metadata_path, 1)
            summary['eval_flow_loss'] = round(eval_flow_loss(unwrapped, eval_ds, a.eval_timesteps), 6)
        Path(a.output_path).mkdir(parents=True, exist_ok=True)
        (Path(a.output_path) / 'train_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
