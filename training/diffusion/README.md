# GCMP for image models: MOSS-Image (preview)

Train GCMP adapters on [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image), a 5B
text-to-image model (Apache-2.0), and compare them with LoRA on the same data.

This is a preview. The training and sampling scripts work end to end, but the
results table below is still empty, and ComfyUI loading is not available yet.

## What it does

- **Same training stack for both adapters.** Training uses
  [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)'s MOSS-Image
  pipeline, flow-matching loss and training loop for both GCMP and LoRA. The only
  difference between runs is the adapter.
- **Same layers for both adapters.** GCMP wraps the projections DiffSynth's default
  LoRA uses on MOSS-Image: `q, k, v, o, ffn_up_gate, ffn_down` in all 42 DiT blocks,
  plus `qkv, proj, ffn_gate, ffn_up, ffn_down` in the 2 text refiner blocks. The LoRA
  baseline targets exactly the same layers. `--adapter_scope blocks` limits both
  adapters to the DiT blocks.
- **Frozen text encoder.** The text encoder stays frozen, as the MOSS-Image team
  recommends.
- **Adapter format.** GCMP adapters are saved in the usual GCMP format
  (`adapter_config.json` + `adapter_model.safetensors`, bf16 by default).

## Install

Run this in the environment created by `./install.sh`:

```bash
bash training/diffusion/install_diffusion.sh
```

It installs DiffSynth-Studio without its dependencies (so your torch and
transformers versions stay as they are), adds torchvision if it's missing, and runs
a CPU self-test on a tiny MOSS-Image model.

Model weights are downloaded on first use. Set
`DIFFSYNTH_DOWNLOAD_SOURCE=huggingface` to download from Hugging Face. ModelScope
is the default.

## Data

`prepare_moss_data.py` builds the train and held-out eval folders from a folder of
images (captions in same-name `.txt` files, or one `--caption` for all) or from a
Hugging Face dataset. Quick test with the 5-image DreamBooth dog set:

```bash
python training/diffusion/prepare_moss_data.py --hf_dataset diffusers/dog-example \
  --caption "a photo of sks dog" --out data/dog
DATA=data/dog/train EVAL=data/dog/eval PROMPTS=training/diffusion/dog_prompts.txt \
  bash training/diffusion/run_moss_compare.sh
```

Each folder holds the images plus a `metadata.csv`:

```csv
image,prompt
img_001.jpg,"a photo of sks dog sitting on a red sofa"
img_002.jpg,"a photo of sks dog running on the beach"
```

For a fair comparison, keep a few held-out images in a second folder (same
format). Training then reports a fixed-noise validation loss on them for every
adapter.

## Train

```bash
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface

# GCMP
accelerate launch training/diffusion/train_moss_image.py --adapter gcmp \
  --dataset_base_path data/mydata --dataset_metadata_path data/mydata/metadata.csv \
  --dataset_repeat 50 --num_epochs 5 --learning_rate 1e-4 --use_gradient_checkpointing \
  --eval_base_path data/myeval --eval_metadata_path data/myeval/metadata.csv \
  --output_path runs/moss/gcmp

# LoRA baseline, same layers and settings
accelerate launch training/diffusion/train_moss_image.py --adapter lora --lora_rank 32 \
  ...same flags... --output_path runs/moss/lora32
```

Each run writes its checkpoints and a `train_summary.json` with:
- trainable parameters
- adapter file size
- seconds per step
- peak GPU memory
- held-out flow-matching loss

All of DiffSynth's training flags also work (offload, FP8, gradient accumulation, `--save_steps`, …).

## Generate

```bash
python training/diffusion/generate_moss_image.py --prompts training/diffusion/example_prompts.txt \
  --out samples/gcmp --gcmp runs/moss/gcmp/epoch-4
python training/diffusion/generate_moss_image.py --prompts ... --out samples/lora32 \
  --lora runs/moss/lora32/epoch-4.safetensors
python training/diffusion/generate_moss_image.py --prompts ... --out samples/base
```

Every run uses the same prompts and seeds. Each output folder also gets a
`timing.json` with the adapter's size, load time and seconds per image.

## Full comparison in one command

```bash
DATA=data/mydata EVAL=data/myeval PROMPTS=my_prompts.txt bash training/diffusion/run_moss_compare.sh
```

This trains GCMP, LoRA r=16 and LoRA r=32 on the same data, generates the same
prompts and seeds with each adapter and with no adapter, and writes:
- `compare.jpg`: images side by side
- `compare.md`: size, load time and speed
- `summary.md`: parameters, size, step time, peak memory and validation loss

## Hardware

MOSS-Image is a 5B DiT with a 9B text encoder. Training at 1024×1024 with gradient
checkpointing fits on a 48 GB GPU, such as an A40 or L40S. For 24 GB cards, use
DiffSynth's `--enable_model_cpu_offload` or lower `--max_pixels`.

## Results

To be filled in.

| Adapter | Trainable params | Size | s / step | Peak GPU | Held-out loss |
|---|---:|---:|---:|---:|---:|
| LoRA r=16 | | | | | |
| LoRA r=32 | | | | | |
| GCMP | | | | | |

## Not yet supported

- Loading GCMP adapters in ComfyUI.
- Krea 2 and other image models.
- Multi-adapter serving for image models.
