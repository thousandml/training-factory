# GCMP for ComfyUI

GCMP is a full-rank alternative to LoRA with much smaller adapter files. This folder plugs GCMP
into ComfyUI's own adapter system, so it works on any model ComfyUI supports (SD1.5, SDXL,
Flux, Wan, Qwen-Image, HunyuanVideo and others) with the nodes you already use:

- **Use an adapter:** GCMP files go in `models/loras` and load with the regular **Load LoRA**
  nodes (including LoRA stacks) or with **Load GCMP Adapter**. ComfyUI merges the adapter into
  the weights when the model loads, so generation runs at normal speed with no extra VRAM, and
  the strength slider works. Bypass mode is there for quantized or offloaded models.
- **Train an adapter:** ComfyUI's built-in **Train LoRA** node gets **GCMP** in its `algorithm`
  list. Everything else (dataset nodes, Save LoRA Weights, loss graph) stays the same.
- **Convert LoRAs you already have:** `lora_to_gcmp.py` turns a LoRA into a GCMP adapter
  without its training data.

> GCMP's core is a compiled binary (source-available, not open source). What it does, the one network request it makes, and how to check it: [docs/COMPILED_COMPONENTS.md](../docs/COMPILED_COMPONENTS.md).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/thousandml/training-factory
pip install -r training-factory/requirements.txt   # timm, for the training-data check
```

Restart ComfyUI. (ComfyUI Manager installs `requirements.txt` for you.) The log should show the node pack loading, and **Load GCMP Adapter** appears
under `loaders/GCMP`. It needs a recent ComfyUI (one that has the Train LoRA node).

The GCMP core is a compiled module in `training/`. The current build is for **Linux x86-64 with
Python 3.12**. On other platforms the node reports which build it needs. Native GPU kernels are
optional: without them GCMP falls back to a slower pure-PyTorch path, which only matters for
training and bypass mode (merged generation runs at base speed either way).

## Train a GCMP adapter in ComfyUI

1. Put your images in `ComfyUI/input/<folder>`, each with a same-name `.txt` caption.
2. Load `comfyui/workflows/train_gcmp.json` (drag it onto the canvas), pick your checkpoint and
   folder, and run (`train_gcmp_krea2_raw.json`, `train_gcmp_moss_image.json` and
   `train_gcmp_minimax_h3_image.json` for those models). For Flux, Wan, Qwen-Image and similar, swap the checkpoint loader for your
   usual model/CLIP/VAE loaders; the training part is the same.
3. The adapter is saved to `ComfyUI/output/loras/`. Move it to `ComfyUI/models/loras/`.

Settings that differ from LoRA:
- `algorithm`: **GCMP** (`rank` is ignored).
- `learning_rate`: **5e-5** (what matched LoRA on SDXL and Krea 2); try 1e-4 if it learns too slowly.
  ComfyUI's LoRA default of 5e-4 is tuned for LoRA's scaling and is too high for GCMP.
- `bypass_mode`: **on**. GCMP trains on activations in bypass mode; with it off, GCMP rebuilds each
  layer's full weight change at every step, which is slower.
- `lora_dtype`: fp32 is the safest.
- Layers: with GCMP the node trains only the attention and MLP projections inside the model's
  repeated blocks. Timestep/text embeddings, modulation layers, the input and output layers,
  biases and norms stay frozen (LoRA keeps ComfyUI's default of training everything). A full-rank
  change to those global layers moves every block at once and damaged the images in our first
  Krea 2 run.

## Content policy

GCMP may not be used for sexual, nude or suggestive content of any kind (adult content included),
or for violent, hateful, deceptive or illegal content. See "Acceptable Use" (Section 12) in the
ThousandML license.

Before a GCMP training starts, the node checks every training image and caption. Images are checked
by two open image classifiers (Falconsai/nsfw_image_detection and Freepik/nsfw_image_detector),
and captions against a list of banned words. If anything is flagged, training stops and the
flagged images or captions are listed; remove them and start again. The classifiers download once
from Hugging Face (about 1 GB) and run on your own GPU; nothing is sent to ThousandML. Encode
your images with the **Make Training Dataset** node (as the example workflows do), so the check
sees the real images. The check only applies to GCMP; ComfyUI's own LoRA training is unchanged.

## Generate with it

Use **Load GCMP Adapter** (`mode: merge`) or any LoRA loader, between your model loader and the
sampler. `comfyui/workflows/generate_gcmp.json` is a minimal example.

GCMP works the way LoRA does in every ComfyUI memory mode. The base model is never changed on
disk: ComfyUI patches GCMP into the weights when the model loads and removes it when you change
adapters or strength. In low-VRAM mode (`--lowvram`, `--novram`, or automatically when the model
doesn't fit), ComfyUI re-applies the adapter every time it streams a layer to the GPU; GCMP builds
each layer's change in one indexing step, about as fast as a LoRA patch, so low-VRAM generation
keeps working at normal speed. `mode: bypass` keeps the weights untouched and applies GCMP during
the forward pass, for quantized or offloaded models.

## Convert LoRAs you already have

A LoRA and a GCMP adapter reach the same result with different weights, so the LoRA's numbers
can't be translated directly. Instead the LoRA generates images and GCMP learns from them. With
ComfyUI running:

```bash
python comfyui/lora_to_gcmp.py --comfy_dir ~/ComfyUI --ckpt sd_xl_base_1.0.safetensors \
    --lora my_character.safetensors --prompts my_prompts.txt
```

`my_prompts.txt`: the LoRA's trigger words in 20–40 different scenes, poses and styles, plus a few
plain prompts without the trigger. The result is `models/loras/my_character_gcmp.safetensors`.
Add more `--lora` arguments to convert several. Compare a few images from the original LoRA and
the GCMP version before deleting anything.

## File format

A normal `.safetensors` file. Each adapted layer has one tensor named
`<model weight key>.gcmp_coef` (for example
`diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.gcmp_coef`). Files trained with
ComfyUI's Train LoRA node also contain the bias and norm offsets that node always trains
(`.diff_b`, `.diff`), which ComfyUI loads the usual way.

## Krea 2

Krea recommends training adapters on **Krea 2 RAW** and generating with **Krea 2 Turbo**, and GCMP
works the same way: train on RAW, then load the GCMP file onto Turbo.
`workflows/train_gcmp_krea2_raw.json` and `workflows/generate_gcmp_krea2_turbo.json` use the
files from [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) (`UNETLoader` +
`CLIPLoader` type `krea2` + `qwen_image_vae`). Turbo uses ComfyUI's template settings: 8 steps,
CFG 1, euler, simple. Training the 12.9B RAW model in bf16 needs an 80 GB GPU; with the fp8 files,
train in bypass mode. Krea 2 is under the Krea 2 Community License; check its terms for
commercial use.

To convert a Krea 2 LoRA:

```bash
python comfyui/lora_to_gcmp.py --comfy_dir ~/ComfyUI --unet krea2_turbo_bf16.safetensors \
    --clip qwen3vl_4b_bf16.safetensors --clip_type krea2 --vae qwen_image_vae.safetensors \
    --gen_steps 8 --cfg 1 --scheduler simple --lora krea2_softwatercolor.safetensors --prompts my_prompts.txt
```

(This generates the teaching images and trains on the same model. Use `--unet` RAW for both if you
prefer to train on RAW, with RAW's sampling settings.)

## MOSS-Image

ComfyUI supports MOSS-Image natively. `workflows/train_gcmp_moss_image.json` and
`generate_gcmp_moss_image.json` use the files from
[Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) (base model, int8): CLIPLoader type
`moss_image`, the Flux 2 small VAE and `EmptyFlux2LatentImage`; 25 steps, CFG 2.5, `er_sde`, simple,
as in ComfyUI's template. The int8 weights are quantized, so train in bypass mode.

## MiniMax H3 Image

ComfyUI supports MiniMax H3 Image natively. It uses its own **MiniMax H3 Image Conditioning** node
(prompt + size, which also makes the latent) instead of CLIPTextEncode + EmptyLatentImage;
`workflows/train_gcmp_minimax_h3_image.json` and `generate_gcmp_minimax_h3_image.json` follow
ComfyUI's template: int8 model from Comfy-Org/MiniMax-H3-Image, the 32B Qwen3-VL text encoder
(CLIPLoader type `minimax`), 2048×2048, 6 steps, CFG 1, euler, simple. Train in bypass mode
(int8 weights). An 80 GB GPU is recommended.

License: the MiniMax H3 licenses exclude the US, EU, UK and South Korea unless MiniMax approves
your request, and they forbid training other models on H3's outputs. Training GCMP on your own
images is fine; `lora_to_gcmp.py` refuses H3 because it trains on images the model generates.

## Test on a GPU

```bash
bash comfyui/run_comfyui_test.sh                  # SDXL base 1.0
MODEL=krea2 bash comfyui/run_comfyui_test.sh      # Krea 2: train on RAW, generate with Turbo
MODEL=moss bash comfyui/run_comfyui_test.sh       # MOSS-Image base
MODEL=h3 bash comfyui/run_comfyui_test.sh         # MiniMax H3 Image (2048x2048 generation)
```

This installs ComfyUI (keeping your torch), downloads the model files and the DreamBooth corgi
photos, trains GCMP, LoRA r=16 and LoRA r=32 with the Train LoRA node, and generates the same
prompts and seeds with each. Results: `runs/comfyui_<model>/summary.md` and `compare.jpg`.
Krea 2 in bf16 needs an 80 GB GPU; for 48 GB, add
`KREA_RAW=krea2_raw_fp8_scaled.safetensors KREA_TURBO=krea2_turbo_fp8_scaled.safetensors KREA_TE=qwen3vl_4b_fp8_scaled.safetensors`.

## Results so far

**Krea 2** (trained on RAW fp8, generated with Turbo, 400 steps on 5 corgi photos, one A40,
GCMP on the block projections only):

| Adapter | LR | File | Adapter params | Train s/step | Generation s/image | First image incl. load |
|---|---:|---:|---:|---:|---:|---:|
| Base (Turbo) | – | – | – | – | 11.2 | 27.1 s |
| GCMP | 5e-5 | 7.3 MB | 1.8M | 12.6 | 11.1 | 31.3 s |
| LoRA r=16 | 1e-4 | 235 MB | 58.7M | 5.0 | 11.2 | 13.3 s |
| LoRA r=32 | – | 470 MB | 117.3M | 5.0 | 11.2 | – |

GCMP learns the corgi as well as LoRA r=16 on the same prompts and seeds, with no blur and no
leakage into the cat prompt. In the watercolor prompt GCMP keeps the corgi's pointed ears, where
LoRA r=16 drifts to a different dog. The file is 32× smaller and merged GCMP generates at base
speed. Two costs: training is ~2.5× slower per step, and the first GCMP image took 31.3 s vs 27.1 s
for base and 13.3 s for LoRA. The extra time is the one-time merge when the model loads; later
images run at base speed.

An earlier Krea run that trained GCMP on every linear layer, including timestep conditioning,
input and output layers, gave blurry, "felted" images on every prompt. Training only the block
projections fixed it; that is now the default.
