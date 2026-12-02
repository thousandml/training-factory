#!/usr/bin/env bash
# One-command GPU test of GCMP inside AI Toolkit (ostris/ai-toolkit), on SDXL.
#
#   bash aitoolkit/run_aitoolkit_test.sh
#
# 1. clones AI Toolkit into $AITK (default /root/gcmp_test/ai-toolkit) and installs its requirements
#    (keeping the torch you already have), then links the GCMP extension into ai-toolkit/extensions,
# 2. makes the DreamBooth corgi dataset (5 photos, caption "a photo of sks dog"),
# 3. trains GCMP and LoRA r=16 with the same settings (SDXL, 1024px, $STEPS steps, AdamW), with
#    sample images from the same prompts and seeds at the end,
# 4. writes $OUT/summary.md: file size, adapter tensors, train time.
#
# Options (env): AITK, OUT, STEPS (400), CASES (gcmp,lora16), GCMP_LR (5e-5), LORA_LR (1e-4), HF_HOME.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
AITK=${AITK:-/root/gcmp_test/ai-toolkit}
OUT=${OUT:-$REPO/runs/aitoolkit_sdxl}
STEPS=${STEPS:-400}
CASES=${CASES:-gcmp,lora16}
mkdir -p "$OUT"

# 1. AI Toolkit + the GCMP extension
if [[ ! -f $AITK/run.py ]]; then
  git clone --depth 1 https://github.com/ostris/ai-toolkit "$AITK"
fi
python - > /tmp/aitk_constraints.txt <<'EOF'
from importlib.metadata import version, PackageNotFoundError
for p in ('torch', 'torchvision', 'torchaudio'):
    try: print(f'{p}=={version(p)}')
    except PackageNotFoundError: pass
EOF
pip install -q -r "$AITK/requirements.txt" -c /tmp/aitk_constraints.txt
ln -sfn "$REPO/aitoolkit/thousandml_gcmp" "$AITK/extensions/thousandml_gcmp"

# 2. dataset
DS=$OUT/dataset
if [[ ! -d $DS ]]; then
  DB=$REPO/data/dreambooth
  [[ -d $DB/dataset/dog6 ]] || git clone --depth 1 https://github.com/google/dreambooth.git "$DB"
  python - "$DB/dataset/dog6" "$DS" <<'EOF'
import sys
from pathlib import Path
from PIL import Image, ImageOps
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True)
for i, f in enumerate(sorted(src.glob('*.jp*g'))):
    ImageOps.fit(Image.open(f).convert('RGB'), (1024, 1024), Image.LANCZOS).save(dst / f'{i:03d}.png')
    (dst / f'{i:03d}.txt').write_text('a photo of sks dog')
print('dataset:', len(list(dst.glob('*.png'))), 'images ->', dst)
EOF
fi

# 3. train each case with the same config
write_config() {  # name type lr
  cat > "$OUT/$1.yaml" <<EOF
job: extension
config:
  name: "$1"
  process:
    - type: 'sd_trainer'
      training_folder: "$OUT/train"
      device: cuda:0
      network:
        type: "$2"
        linear: 16
        linear_alpha: 16
      save:
        dtype: $( [[ $2 == gcmp ]] && echo float32 || echo float16 )
        save_every: $STEPS
        max_step_saves_to_keep: 1
      datasets:
        - folder_path: "$DS"
          caption_ext: "txt"
          caption_dropout_rate: 0.0
          cache_latents_to_disk: true
          resolution: [ 1024 ]
      train:
        batch_size: 1
        steps: $STEPS
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "ddpm"
        optimizer: "adamw"
        lr: $3
        dtype: bf16
        skip_first_sample: true
      model:
        name_or_path: "stabilityai/stable-diffusion-xl-base-1.0"
        is_xl: true
      sample:
        sampler: "ddpm"
        sample_every: $STEPS
        width: 1024
        height: 1024
        prompts:
          - "a photo of sks dog sitting on a red sofa"
          - "a photo of sks dog running on a beach at sunset"
          - "a watercolor painting of sks dog"
          - "a photo of sks dog wearing a small blue raincoat in the rain"
          - "a photo of a cat sitting on a red sofa"
        neg: ""
        seed: 0
        walk_seed: false
        guidance_scale: 7
        sample_steps: 30
meta:
  name: "[name]"
  version: '1.0'
EOF
}

echo "| Adapter | File (MB) | Adapter tensors | Train time (s) |" > "$OUT/summary.md"
echo "|---|---:|---:|---:|" >> "$OUT/summary.md"
for c in $(echo "$CASES" | tr ',' ' '); do
  case $c in
    gcmp) write_config sdxl_gcmp gcmp "${GCMP_LR:-5e-5}"; name=sdxl_gcmp ;;
    lora16) write_config sdxl_lora16 lora "${LORA_LR:-1e-4}"; name=sdxl_lora16 ;;
    *) echo "unknown case $c (use gcmp, lora16)"; exit 1 ;;
  esac
  rm -rf "$OUT/train/$name"
  echo "### training $name"
  t0=$(date +%s)
  (cd "$AITK" && python run.py "$OUT/$name.yaml") 2>&1 | tee "$OUT/$name.log"
  t1=$(date +%s)
  grep -E "GCMP" "$OUT/$name.log" | head -5 || true
  f=$(ls -t "$OUT/train/$name"/*.safetensors | head -1)
  python - "$f" "$name" "$((t1 - t0))" >> "$OUT/summary.md" <<'EOF'
import os, sys
from safetensors import safe_open
f, name, secs = sys.argv[1:]
with safe_open(f, 'pt') as s:
    keys = list(s.keys())
n = sum(k.endswith('.gcmp_coef') for k in keys) if 'gcmp' in name else sum(k.endswith('lora_up.weight') or k.endswith('lora_B.weight') for k in keys)
print(f'| {name} | {os.path.getsize(f) / 1e6:.2f} | {n} | {secs} |')
EOF
done
cat "$OUT/summary.md"
echo "samples: $OUT/train/*/samples/   adapters: $OUT/train/*/*.safetensors"
echo "To check the GCMP file in ComfyUI, copy it to ComfyUI/models/loras and load it with Load LoRA."
