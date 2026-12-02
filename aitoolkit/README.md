# GCMP for AI Toolkit

This folder adds GCMP to [AI Toolkit](https://github.com/ostris/ai-toolkit) as a new network type.
Your AI Toolkit configs stay the same except for one line: `network: type: gcmp` instead of
`type: lora`. Nothing in AI Toolkit is edited. The extension adds the new type when AI Toolkit
loads its extensions at the start of a job, so it works from the command line and from the UI.

The file AI Toolkit saves loads in ComfyUI with the normal **Load LoRA** node once the GCMP node pack
is installed there (see `comfyui/README.md`).

> GCMP's core is a compiled binary (source-available, not open source). What it does, the one network request it makes, and how to check it: [docs/COMPILED_COMPONENTS.md](../docs/COMPILED_COMPONENTS.md).

## Install

Clone training-factory anywhere and link the extension into AI Toolkit's `extensions` folder:

```bash
git clone https://github.com/thousandml/training-factory
ln -s "$(pwd)/training-factory/aitoolkit/thousandml_gcmp" /path/to/ai-toolkit/extensions/thousandml_gcmp
```

Use a link, not a copy: the extension finds the compiled GCMP files through it. If you must copy
the folder, set `THOUSANDML_TRAINING_FACTORY=/path/to/training-factory`.

Requirements: Linux x86-64 or WSL2, and AI Toolkit running on **Python 3.12** (AI Toolkit
recommends 3.12 too). A native Windows build is in progress.

When a job starts you should see `GCMP: network type "gcmp" is available`, and when the network is
built, `GCMP: adapting N block projections (...)`.

## Train

Start from any AI Toolkit LoRA config and change:

```yaml
network:
  type: "gcmp"        # linear / linear_alpha are ignored
save:
  dtype: float32      # GCMP files are small, keep full precision
train:
  optimizer: "adamw"
  lr: 5e-5            # 5e-5 matched LoRA at 1e-4 in our SDXL and Krea 2 tests
```

In the UI, open the job's advanced (YAML) view and set `type: "gcmp"` under `network`.

Ready configs: `examples/train_gcmp_sdxl.yaml` and `examples/train_gcmp_krea2.yaml`.

Which layers: GCMP adapts the attention and MLP projections inside the model's repeated blocks.
Timestep and text embeddings, modulation (adaLN) layers, the input and output layers,
convolutions, biases and norms stay frozen. These are the same layers as in the ComfyUI
integration. A full-rank change to those global layers damaged images in our first Krea 2 run.

Sampling during training, the multiplier, saving and resuming work as they do for LoRA.
`layer_offloading` is not supported with GCMP yet.

## Content policy

GCMP may not be used for sexual, nude or suggestive content of any kind (adult content included),
or for violent, hateful, deceptive or illegal content (see "Acceptable Use", Section 12 of the
ThousandML license). Before a GCMP job starts, the extension checks every image and caption in
the job's dataset folders, plus the sample prompts. If anything is flagged, the job stops and
lists what to remove. Datasets must use `folder_path` so the images can be checked. The image
classifiers (Falconsai/nsfw_image_detection, Freepik/nsfw_image_detector) download once from
Hugging Face and run locally. LoRA jobs are not affected.

## Test

```bash
bash aitoolkit/run_aitoolkit_test.sh     # GPU: GCMP vs LoRA r=16 on SDXL, 400 steps, same settings
AITK=/path/to/ai-toolkit python aitoolkit/test_gcmp_aitk.py   # CPU check of the wiring
```

The GPU test clones AI Toolkit (unless `AITK` points to one), links the extension, trains both
adapters on the DreamBooth corgi photos and writes `runs/aitoolkit_sdxl/summary.md` and sample images.

## File format

The same as GCMP files from ComfyUI: one tensor per adapted layer named `<layer>.gcmp_coef`, using
AI Toolkit's usual layer names (for SDXL `lora_unet_down_blocks_1_..._to_q.gcmp_coef`, for
transformer models `transformer.<layer>.gcmp_coef` or `diffusion_model.<layer>.gcmp_coef`).
ComfyUI maps these names the same way it maps AI Toolkit LoRA files.
