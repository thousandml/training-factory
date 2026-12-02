"""ComfyUI workflows (API format) for training and using GCMP adapters.

python comfyui/workflows.py   # writes comfyui/workflows/*.json

The JSON files can be dropped onto the ComfyUI canvas, or sent to a running ComfyUI with
POST /prompt. They use CheckpointLoaderSimple (SD1.5, SDXL, and other single-file checkpoints);
for Flux, Wan, Qwen-Image and similar, swap in your usual model/CLIP/VAE loader nodes. The GCMP
parts are the same for every model.
"""
import json
from pathlib import Path


def loader_nodes(model):
    """Nodes that load the model, text encoder and VAE.

    model: a checkpoint file name (str), or a dict for split files, e.g.
      {'unet': 'krea2_raw_bf16.safetensors', 'clip': 'qwen3vl_4b_bf16.safetensors',
       'clip_type': 'krea2', 'vae': 'qwen_image_vae.safetensors'}
    Returns (nodes, model_ref, clip_ref, vae_ref)."""
    if isinstance(model, str):
        return ({'1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': model}}},
                ['1', 0], ['1', 1], ['1', 2])
    nodes = {
        '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': model['unet'],
                                                      'weight_dtype': model.get('weight_dtype', 'default')}},
        '1c': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': model['clip'], 'type': model['clip_type'],
                                                       'device': 'default'}},
        '1v': {'class_type': 'VAELoader', 'inputs': {'vae_name': model['vae']}},
    }
    return nodes, ['1', 0], ['1c', 0], ['1v', 0]


def train_workflow(model, dataset_folder, algorithm='GCMP', steps=400, learning_rate=5e-5, rank=16,
                   prefix='loras/gcmp_adapter', bypass_mode=True, batch_size=1, seed=0,
                   gradient_checkpointing=True, offloading=False, checkpoint_depth=2):
    """Train an adapter on a folder in ComfyUI/input (images with same-name .txt captions).
    model: checkpoint file name, or a dict of split files (see loader_nodes)."""
    wf, m, clip, vae = loader_nodes(model)
    wf.update({
        '2': {'class_type': 'LoadImageTextDataSetFromFolder', 'inputs': {'folder': dataset_folder}},
        '3': {'class_type': 'MakeTrainingDataset',
              'inputs': {'images': ['2', 0], 'texts': ['2', 1], 'vae': vae, 'clip': clip}},
        '4': {'class_type': 'TrainLoraNode', 'inputs': {
            'model': m, 'latents': ['3', 0], 'positive': ['3', 1],
            'batch_size': batch_size, 'grad_accumulation_steps': 1, 'steps': steps,
            'learning_rate': learning_rate, 'rank': rank, 'optimizer': 'AdamW', 'loss_function': 'MSE',
            'seed': seed, 'training_dtype': 'bf16', 'lora_dtype': 'fp32', 'quantized_backward': False,
            'algorithm': algorithm, 'gradient_checkpointing': gradient_checkpointing,
            # depth 1 is the whole diffusion model (no memory saved); depth 2 checkpoints each block
            'checkpoint_depth': checkpoint_depth,
            'offloading': offloading, 'existing_lora': '[None]', 'bucket_mode': False, 'bypass_mode': bypass_mode}},
        '5': {'class_type': 'SaveLoRA', 'inputs': {'lora': ['4', 0], 'prefix': prefix, 'steps': ['4', 2]}},
        '6': {'class_type': 'LossGraphNode', 'inputs': {'loss': ['4', 1], 'filename_prefix': prefix + '_loss'}},
    })
    return wf


def generate_workflow(model, prompt, seed=0, adapter=None, adapter_type='gcmp', strength=1.0,
                      negative='', width=1024, height=1024, steps=30, cfg=7.0, prefix='gcmp/out',
                      sampler='euler', scheduler='normal', mode='merge'):
    """Generate one image, optionally with a GCMP adapter (or a LoRA, for comparison).
    model: checkpoint file name, or a dict of split files (see loader_nodes); for MiniMax H3 Image
    add 'conditioning': 'minimax_h3_image'."""
    model_spec = model
    wf, model, clip, vae = loader_nodes(model)
    if adapter and adapter_type == 'gcmp':
        wf['2'] = {'class_type': 'GCMPLoader', 'inputs': {'model': model, 'adapter_name': adapter,
                                                           'strength': strength, 'mode': mode}}
        model = ['2', 0]
    elif adapter:
        wf['2'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': model, 'lora_name': adapter,
                                                                    'strength_model': strength}}
        model = ['2', 0]
    if isinstance(model_spec, dict) and model_spec.get('conditioning') == 'minimax_h3_image':
        # MiniMax H3 Image: its own conditioning node makes the prompt conditioning and the latent;
        # the negative is zeroed (CFG 1), as in ComfyUI's template
        wf.update({
            '3': {'class_type': 'MiniMaxH3ImageConditioning',
                  'inputs': {'clip': clip, 'prompt': prompt, 'width': width, 'height': height}},
            '4': {'class_type': 'ConditioningZeroOut', 'inputs': {'conditioning': ['3', 0]}},
        })
        latent = ['3', 1]
    else:
        wf.update({
            '3': {'class_type': 'CLIPTextEncode', 'inputs': {'text': prompt, 'clip': clip}},
            '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': negative, 'clip': clip}},
            '5': {'class_type': (model_spec.get('latent_node', 'EmptyLatentImage') if isinstance(model_spec, dict)
                                 else 'EmptyLatentImage'),
                  'inputs': {'width': width, 'height': height, 'batch_size': 1}},
        })
        latent = ['5', 0]
    wf.update({
        '6': {'class_type': 'KSampler', 'inputs': {
            'model': model, 'positive': ['3', 0], 'negative': ['4', 0], 'latent_image': latent,
            'seed': seed, 'steps': steps, 'cfg': cfg, 'sampler_name': sampler, 'scheduler': scheduler,
            'denoise': 1.0}},
        '7': {'class_type': 'VAEDecode', 'inputs': {'samples': ['6', 0], 'vae': vae}},
        '8': {'class_type': 'SaveImage', 'inputs': {'images': ['7', 0], 'filename_prefix': prefix}},
    })
    return wf


if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'workflows'
    out.mkdir(exist_ok=True)
    ck = 'sd_xl_base_1.0.safetensors'
    (out / 'train_gcmp.json').write_text(json.dumps(
        train_workflow(ck, 'my_dataset', prefix='loras/my_gcmp'), indent=2) + '\n')
    (out / 'generate_gcmp.json').write_text(json.dumps(
        generate_workflow(ck, 'a photo of sks dog on a beach at sunset', adapter='my_gcmp.safetensors',
                          prefix='gcmp/sample'), indent=2) + '\n')
    krea_raw = {'unet': 'krea2_raw_bf16.safetensors', 'clip': 'qwen3vl_4b_bf16.safetensors',
                'clip_type': 'krea2', 'vae': 'qwen_image_vae.safetensors'}
    krea_turbo = dict(krea_raw, unet='krea2_turbo_bf16.safetensors')
    (out / 'train_gcmp_krea2_raw.json').write_text(json.dumps(
        train_workflow(krea_raw, 'my_dataset', prefix='loras/my_gcmp_krea2'), indent=2) + '\n')
    (out / 'generate_gcmp_krea2_turbo.json').write_text(json.dumps(
        generate_workflow(krea_turbo, 'a photo of sks dog on a beach at sunset', adapter='my_gcmp_krea2.safetensors',
                          steps=8, cfg=1.0, scheduler='simple', prefix='gcmp/krea2'), indent=2) + '\n')
    h3 = {'unet': 'minimax_h3_image_pruned_int8_convrot.safetensors',
          'clip': 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 'clip_type': 'minimax',
          'vae': 'minimax_h3_image_vae_fp16.safetensors', 'conditioning': 'minimax_h3_image'}
    (out / 'train_gcmp_minimax_h3_image.json').write_text(json.dumps(
        train_workflow(h3, 'my_dataset', prefix='loras/my_gcmp_h3', bypass_mode=True), indent=2) + '\n')
    (out / 'generate_gcmp_minimax_h3_image.json').write_text(json.dumps(
        generate_workflow(h3, 'a photo of sks dog on a beach at sunset', adapter='my_gcmp_h3.safetensors',
                          width=2048, height=2048, steps=6, cfg=1.0, scheduler='simple', prefix='gcmp/h3'),
        indent=2) + '\n')
    moss = {'unet': 'moss_image_base_int8_convrot.safetensors', 'clip': 'qwen3.5_9b_int8_convrot.safetensors',
            'clip_type': 'moss_image', 'vae': 'flux2-vae_small.safetensors', 'latent_node': 'EmptyFlux2LatentImage'}
    (out / 'train_gcmp_moss_image.json').write_text(json.dumps(
        train_workflow(moss, 'my_dataset', prefix='loras/my_gcmp_moss'), indent=2) + '\n')
    (out / 'generate_gcmp_moss_image.json').write_text(json.dumps(
        generate_workflow(moss, 'a photo of sks dog on a beach at sunset', adapter='my_gcmp_moss.safetensors',
                          steps=25, cfg=2.5, sampler='er_sde', scheduler='simple', prefix='gcmp/moss'), indent=2) + '\n')
    print('wrote', sorted(p.name for p in out.glob('*.json')))
