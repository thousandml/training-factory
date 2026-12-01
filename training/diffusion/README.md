# GCMP for image models: MOSS-Image (preview)

Train GCMP adapters on [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image), a 5B
text-to-image model (Apache-2.0), and compare them with LoRA on the same data.

This is a preview. Training and sampling work end to end, and there are first results
below. ComfyUI loading isn't available yet, and GCMP generation is slower than LoRA until
merging is added.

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

## Merge, strength and stacking

GCMP can be folded into the model weights before generating. The merged model is a plain
MOSS-Image DiT, so it runs at base speed with no extra VRAM, and the images match GCMP as
separate layers.

```bash
# one adapter, merged
python training/diffusion/generate_moss_image.py --prompts p.txt --out out --merge --gcmp adapters/dog
# strength and stacking (strength after the colon)
python training/diffusion/generate_moss_image.py --prompts p.txt --out out --merge \
    --gcmp adapters/style:0.7 adapters/character:1.0
```

In Python: `moss_gcmp.merge_gcmp(pipe.dit, adapter_dir, strength=0.8)`. Calling it again with
`-0.8` undoes it. `run_moss_compare.sh` generates GCMP samples merged by default (`MERGE=0`
keeps separate layers).

## Disk, VRAM and speed benchmark

```bash
bash training/diffusion/run_adapter_benchmark.sh    # uses the adapters in runs/moss_compare
```

Generates the same prompts with base, LoRA r=16 and r=32, GCMP as layers, GCMP merged and
GCMP merged at 0.7. `benchmark.md` reports, for each: file size, size of 100 adapters,
extra VRAM while generating, load or merge time, seconds per image and peak VRAM.
`merged_vs_layers.md` checks that merged GCMP produces the same images.

## Convert an existing LoRA to GCMP

```bash
LORA=path/to/lora.safetensors TEACH_PROMPTS=my_prompts.txt TEST_PROMPTS=my_test_prompts.txt \
  bash training/diffusion/run_lora_to_gcmp.sh
```

A LoRA and a GCMP adapter reach the same result with different weights, so a LoRA can't be
converted by copying its numbers (we tested this; a direct weight fit keeps about 1% of the
LoRA's change). The conversion copies behaviour instead: the LoRA generates images for
`TEACH_PROMPTS` (its trigger in many scenes and styles, plus a few plain prompts), and GCMP
is trained on them. No original training data is needed. Then both generate `TEST_PROMPTS`,
which were not used for the conversion, and `fidelity.md` reports how close the GCMP images
are to the LoRA images, with the base model as the scale. The same approach works for a
fine-tuned checkpoint as the teacher.

## Multi-concept test (do subjects blend?)

Several subjects trained into ONE adapter, each with its own trigger. The default set from
the DreamBooth dataset is three dogs that look alike (a fluffy corgi, a chow, a border collie)
and a grey cat:

```bash
bash training/diffusion/run_multi_concept.sh
```

This clones the DreamBooth dataset, builds `data/multi` with `prepare_multi_concept.py`
(one photo per subject held out for the validation loss), trains GCMP, LoRA r=16 and
LoRA r=32 with the same settings (about 400 steps), generates solo, pair and plain-class
prompts, and scores the images with `eval_multi_concept.py`. That script finds each
animal with OWLv2, crops it and matches it to the nearest trained subject with DINOv2.
`multi_concept_eval.md` reports:
- solo: how often the right subject shows up
- pair: how often both subjects show up as two different identities, and how often they
  blended into one or one was missing
- class: how close "a photo of a dog" gets to a trained subject (lower means less leaking)

Use your own subjects with `prepare_multi_concept.py --concept "<trigger> <class>=<folder>"`
(repeat for each subject), then `DATA=<out> bash training/diffusion/run_multi_concept.sh`.

## Niche-concept test: latex balloons

Base models mostly draw round or foil balloons. This test checks whether an adapter can teach
shapes and states the base model gets wrong (heart, pear, over-inflated with a long neck), let
you control size and interaction, and still leave foil balloons and unrelated prompts alone.

```bash
bash training/diffusion/run_balloon.sh   # stage 1: download photos + caption + filter, then stops
# look through data/balloon_raw/kept and delete or fix anything wrong
bash training/diffusion/run_balloon.sh   # stage 2: train, generate, score
```

- `fetch_openverse.py` downloads Creative Commons photos from Openverse (mature results excluded)
  and records the source, creator and license in `attribution.csv`.
- `vlm_tools.py caption` uses Qwen2.5-VL to caption each photo (material, shape, inflation,
  size, color, people), drops foil, non-balloon and unsafe photos, and caps each shape so round
  balloons don't swamp the rare ones. `review.csv` lists every photo and why it was kept or not.
- `vlm_tools.py score` asks yes/no questions about every generated image (for example "Is there
  a heart-shaped balloon?", "Is the balloon made of shiny metallic foil?") and reports accuracy
  for concept, control and preserve prompts (`balloon_prompts.json`).
- `BATCH_TEST=1` also trains GCMP and LoRA r=16 with gradient accumulation 4, the same number
  of optimizer steps with 4x the images per step.

Use your own photos by putting them in `data/balloon_raw/images` and running with `FETCH=0`.

## Hardware

MOSS-Image is a 5B DiT with a 9B text encoder. Training at 1024×1024 with gradient
checkpointing fits on a 48 GB GPU, such as an A40 or L40S. For 24 GB cards, use
DiffSynth's `--enable_model_cpu_offload` or lower `--max_pixels`.

## Results

### MOSS-Image-Base, DreamBooth dog (first run)

Setup: MOSS-Image-Base in bf16, one A40 48 GB. The 5-image `diffusers/dog-example` set
with the caption "a photo of sks dog", split into 4 training images and 1 held-out image.
Each adapter ran 1,000 steps (4 images × 50 repeats × 5 epochs) at learning rate 1e-4 with
gradient checkpointing, on the same 262 layers (DiT blocks + text refiner). Sampling used
50 steps, CFG 3.0, 1024×1024, the prompts in `dog_prompts.txt`, and seeds 0 and 1.

| Adapter | Trainable params | Adapter file | Held-out flow loss ↓ | Train s/step | Peak GPU | Generation s/image |
|---|---:|---:|---:|---:|---:|---:|
| LoRA r=16 | 38.8M | 77.7 MB | 0.818 | 3.3 | 29.7 GB | 74 |
| LoRA r=32 | 77.7M | 155.4 MB | 0.845 | 3.3 | 30.0 GB | 74 |
| **GCMP** | **1.4M** | **2.9 MB** | **0.806** | 9.0 | 29.5 GB | 229 |

![MOSS-Image dog comparison: base, GCMP, LoRA r=16, LoRA r=32](../../docs/images/moss_dog_compare.jpg)

*Columns: base model, GCMP, LoRA r=16, LoRA r=32. Rows: the prompts in `dog_prompts.txt`
(sofa, beach, watercolor, raincoat, cat on a sofa), each with seeds 0 and 1.*

What this run shows:

- **Same subject learning.** All three adapters learn the dog: the base model draws a
  generic dog for "sks dog", and all three adapters draw the corgi from the training
  photos. GCMP's images are about as close to LoRA r=32's as LoRA r=16's are (average
  pixel difference 13–49 vs 11–60), from a file 27× smaller than LoRA r=16 and 54×
  smaller than LoRA r=32.
- **All three overfit.** 1,000 steps on 4 photos is too many, so all three adapters carry
  the orange studio background into other scenes, ignore "watercolor", and pull the cat
  prompt toward the dog. This comes from the training settings, not the adapter type.
  A shorter run is next (`EPOCHS=1`).
- **The held-out loss uses one image.** It's very noisy, so treat it as a hint, not a result.
- **GCMP is slower here.** Training is 2.7× slower per step than LoRA. Generation is 3.1×
  slower, because DiffSynth merges LoRA into the weights once, while GCMP is applied at
  every denoising step. Merging GCMP for single-adapter generation is the next fix.

Reproduce:

```bash
bash training/diffusion/install_diffusion.sh       # once, after ./install.sh
python training/diffusion/prepare_moss_data.py --hf_dataset diffusers/dog-example \
  --caption "a photo of sks dog" --out data/dog
DATA=data/dog/train EVAL=data/dog/eval PROMPTS=training/diffusion/dog_prompts.txt \
  bash training/diffusion/run_moss_compare.sh
# results: runs/moss_compare/summary.md, compare.md, compare.jpg
```

Runtime on one A40 is about 7–8 hours for all three adapters plus sampling. Use
`EPOCHS=1` for a shorter run, or `CASES="gcmp lora32"` to skip a case.

### DreamBooth dog, 200 steps

Same setup, but 1 epoch (200 steps), which fixed most of the overfitting.

| Adapter | Adapter file | Held-out flow loss ↓ | Train s/step | Generation s/image |
|---|---:|---:|---:|---:|
| LoRA r=16 | 77.7 MB | 0.804 | 3.3 | 74 |
| LoRA r=32 | 155.4 MB | 0.805 | 3.3 | 74 |
| GCMP | 2.9 MB | 0.805 | 9.0 | 229 (before merging was added) |

![MOSS-Image dog comparison at 200 steps](../../docs/images/moss_dog_compare_200steps.jpg)

- The scenes, the raincoat and real cats came back with all three adapters.
- GCMP keeps the corgi as well as LoRA r=16. Its watercolor images look more like photos, and
  it changes the unrelated cat prompt a bit more than LoRA r=16 does.
- Learning rate: GCMP at 5e-5 (instead of 1e-4) left the cat and watercolor prompts alone but
  mostly lost the dog (held-out loss 0.807). The right learning rate for GCMP is probably in
  between; a 7e-5 run is planned.

### Multi-concept: four subjects in one adapter

`run_multi_concept.sh`: a fluffy corgi, a chow, a border collie and a grey cat from the
DreamBooth set, each with its own trigger, 17 training photos, 408 steps, learning rate 1e-4.
Scored automatically (OWLv2 finds each animal, DINOv2 matches it to the nearest trained subject),
2 seeds per prompt.

| Adapter | Adapter file | Held-out loss ↓ | Solo: right subject | Solo: similarity to subject | Pair: kept apart | Pair: blended or missing | Plain "dog"/"cat" pulled toward a subject (lower = better) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | – | – | 3/8 | 0.13 | 2/12 | 2/12 | 0.20 |
| LoRA r=16 | 77.7 MB | 0.667 | 4/8 | 0.28 | 3/12 | 2/12 | 0.21 |
| LoRA r=32 | 155.4 MB | 0.667 | 3/8 | 0.31 | 2/12 | 5/12 | 0.25 |
| GCMP | 2.9 MB | 0.670 | 4/8 | 0.37 | 4/12 | 1/12 | 0.44 |

What it shows, honestly: the run is too short to answer the blending question. About 100 steps
per subject was enough for every adapter to learn the grey cat, but none of them clearly learned
the three dogs, so most "pair" images show generic dogs. GCMP has the highest similarity to the
subjects and the fewest blended pairs, but with 12 pair images that difference is within noise.
GCMP also pulls the plain "a cat" prompt toward the trained cat the most (0.44), the same
stronger-effect pattern as in the dog run at this learning rate. Next: a longer run
(`REPEAT=72`, about 1,200 steps).

### Niche concept: latex balloons

`run_balloon.sh`: 46 hand-checked Creative Commons photos (21 round, 13 heart, 11 pear,
1 over-inflated with a long neck), 41 for training, about 490 steps. Scored by Qwen2.5-VL with
yes/no questions about each image, 2 seeds per prompt.

| Adapter | Adapter file | Held-out loss ↓ | Concept | Control | Preserve (foil, unrelated) | All |
|---|---:|---:|---:|---:|---:|---:|
| Base | – | – | 23/30 | 17/18 | 20/20 | 60/68 (88%) |
| LoRA r=16 | 77.7 MB | 0.770 | 25/30 | 13/18 | 20/20 | 58/68 (85%) |
| LoRA r=32 | 155.4 MB | 0.771 | 23/30 | 15/18 | 20/20 | 58/68 (85%) |
| GCMP | 2.9 MB | 0.779 | 23/30 | 15/18 | 20/20 | 58/68 (85%) |

What it shows: a tie, and a test that was too easy. MOSS-Image already draws heart, pear and
long-neck latex balloons well, so all four columns look almost the same, and no adapter learned
"over-inflated" or "under-inflated" (those states barely appear in the web photos). All three
adapters left foil balloons and unrelated prompts untouched. A useful version of this test needs
a dataset built around what the base model gets wrong.

### Disk, VRAM and speed (`run_adapter_benchmark.sh`)

The 200-step dog adapters, 10 images each (5 prompts × 2 seeds), 50 steps at 1024×1024, one A40:

| Case | File on disk | 100 adapters on disk | Extra VRAM while generating | Load / merge | Seconds per image | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Base model | – | – | 0 | – | 75.3 | 27.5 GB |
| LoRA r=16 (fused) | 77.7 MB | 7.8 GB | ~0 | 0.5 s | 75.5 | 27.5 GB |
| LoRA r=32 (fused) | 155.4 MB | 15.5 GB | ~0 | 0.7 s | 75.3 | 27.5 GB |
| GCMP, separate layers | 2.9 MB | 0.29 GB | 5.5 MB | 2.9 s | 231.9 | 27.5 GB |
| **GCMP, merged** | **2.9 MB** | **0.29 GB** | ~0 | 6.2 s | **75.4** | 27.5 GB |
| GCMP, merged at 0.7 | 2.9 MB | 0.29 GB | ~0 | 5.7 s | 75.4 | 27.5 GB |

- Merging removes GCMP's generation slowdown: 75.4 s per image, the same as the base model and LoRA.
- Merged GCMP gives practically the same images as GCMP as separate layers (DINO similarity 0.986,
  mean pixel difference 2.1 out of 255), from bf16 rounding of the merged weights.
- Once merged, neither LoRA nor GCMP uses extra VRAM (the ~8 MB is allocator noise). GCMP's
  advantage is on disk (27–54× smaller files) and when many adapters stay loaded side by side.
- Merging takes about 6 seconds, against under 1 second for fusing a LoRA.

### LoRA → GCMP conversion (`run_lora_to_gcmp.sh`)

The 200-step LoRA r=32 dog adapter taught GCMP through 48 generated images (24 prompts × 2 seeds,
none of them the test prompts), 352 steps. On the 5 test prompts × 2 seeds, compared with the
LoRA's own images:

| Images | DINO similarity to the LoRA's images ↑ | Pixel difference ↓ |
|---|---:|---:|
| GCMP converted from the LoRA (2.9 MB) | 0.53 | 36.6 |
| Base model | 0.21 | 41.0 |

The converted adapter picked up the LoRA's corgi (ears, coloring) and is clearly closer to the
LoRA than the base model is, but it is not a faithful copy yet. More teaching prompts and seeds
and longer training are the next things to try.

## Not yet supported

- Loading GCMP adapters in ComfyUI.
- GCMP for SDXL, Flux and other image models (MOSS-Image only for now).
- Krea 2 and other image models.
- Multi-adapter serving for image models.
