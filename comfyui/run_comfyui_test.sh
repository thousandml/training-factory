#!/usr/bin/env bash
# One-command GPU test of GCMP inside ComfyUI, on SDXL (default) or Krea 2.
#
#   bash comfyui/run_comfyui_test.sh                 # SDXL base 1.0
#   MODEL=krea2 bash comfyui/run_comfyui_test.sh     # Krea 2: train on RAW, generate with Turbo
#
# 1. installs ComfyUI in $COMFY (default /workspace/ComfyUI) without changing torch, and links this
#    repo into ComfyUI/custom_nodes,
# 2. downloads the model files and the DreamBooth corgi photos (captions "a photo of sks dog"),
# 3. starts ComfyUI headless, trains GCMP, LoRA r=16 and LoRA r=32 with ComfyUI's own Train LoRA node,
#    then generates the same prompts and seeds with base and each adapter,
# 4. writes $OUT/summary.md (file size, train speed, generation speed) and $OUT/compare.jpg.
#
# Krea 2 (12.9B) in bf16 needs an 80 GB GPU (A100/H100 80GB). On a 48 GB GPU use the fp8 files
# (LoRA is then trained in bypass mode too, because fp8 weights are quantized):
#   MODEL=krea2 KREA_RAW=krea2_raw_fp8_scaled.safetensors KREA_TURBO=krea2_turbo_fp8_scaled.safetensors \
#   KREA_TE=qwen3vl_4b_fp8_scaled.safetensors bash comfyui/run_comfyui_test.sh
#
# Options (env): MODEL, COMFY, OUT, CKPT_REPO/CKPT (SDXL), KREA_REPO/KREA_RAW/KREA_TURBO/KREA_TE,
# STEPS (400), CASES (e.g. gcmp,gcmp@5e-5,lora16,lora32), GCMP_LR (1e-4), LORA_LR (5e-4, ComfyUI's default), SEEDS, PORT,
# TRAIN_SIZE (training image size, default 1024), OFFLOAD=1 (offload weights to CPU while training).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
COMFY=${COMFY:-/workspace/ComfyUI}
MODEL=${MODEL:-sdxl}
OUT=${OUT:-$REPO/runs/comfyui_$MODEL}
CKPT_REPO=${CKPT_REPO:-stabilityai/stable-diffusion-xl-base-1.0}
CKPT=${CKPT:-sd_xl_base_1.0.safetensors}
PORT=${PORT:-8188}
mkdir -p "$OUT"

# 1. ComfyUI + this node pack
if [[ ! -f $COMFY/main.py ]]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY"
fi
python - > /tmp/comfy_constraints.txt <<'EOF'
from importlib.metadata import version, PackageNotFoundError
for p in ('torch', 'torchvision', 'torchaudio', 'numpy', 'transformers', 'safetensors'):
    try: print(f'{p}=={version(p)}')
    except PackageNotFoundError: pass
EOF
pip install -q -r "$COMFY/requirements.txt" -c /tmp/comfy_constraints.txt
ln -sfn "$REPO" "$COMFY/custom_nodes/training-factory"

# 2. model + dataset
fetch() { python "$REPO/comfyui/fetch_model.py" "$1" "$2" "$COMFY/models/$3"; }
case $MODEL in
  sdxl)
    fetch "$CKPT_REPO" "$CKPT" checkpoints
    MODEL_ARGS=(--ckpt "$CKPT" --gen_steps 30 --cfg 7 --sampler euler --scheduler normal --tag sdxl) ;;
  krea2)
    KREA_REPO=${KREA_REPO:-Comfy-Org/Krea-2}
    KREA_RAW=${KREA_RAW:-krea2_raw_bf16.safetensors}
    KREA_TURBO=${KREA_TURBO:-krea2_turbo_bf16.safetensors}
    KREA_TE=${KREA_TE:-qwen3vl_4b_bf16.safetensors}
    fetch "$KREA_REPO" "$KREA_RAW" diffusion_models
    fetch "$KREA_REPO" "$KREA_TURBO" diffusion_models
    fetch "$KREA_REPO" "$KREA_TE" text_encoders
    fetch "$KREA_REPO" qwen_image_vae.safetensors vae
    # Krea's guidance: train on RAW, generate with Turbo (ComfyUI template: 8 steps, CFG 1, euler, simple)
    MODEL_ARGS=(--unet "$KREA_RAW" --gen_unet "$KREA_TURBO" --clip "$KREA_TE" --clip_type krea2
                --vae qwen_image_vae.safetensors --gen_steps 8 --cfg 1 --sampler euler --scheduler simple
                --tag krea2)
    if [[ $KREA_RAW == *fp8* || $KREA_RAW == *int8* ]]; then MODEL_ARGS+=(--lora_bypass); fi ;;
  *) echo "unknown MODEL=$MODEL (use sdxl or krea2)"; exit 1 ;;
esac
TRAIN_SIZE=${TRAIN_SIZE:-1024}
DS_NAME=gcmp_dog_$TRAIN_SIZE
DS=$COMFY/input/$DS_NAME
if [[ ! -d $DS ]]; then
  DB=$REPO/data/dreambooth
  [[ -d $DB/dataset/dog6 ]] || git clone --depth 1 https://github.com/google/dreambooth.git "$DB"
  python - "$DB/dataset/dog6" "$DS" "$TRAIN_SIZE" <<'EOF'
import sys
from pathlib import Path
from PIL import Image, ImageOps
src, dst, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
dst.mkdir(parents=True)
for i, f in enumerate(sorted(src.glob('*.jp*g'))):
    im = ImageOps.fit(Image.open(f).convert('RGB'), (size, size), Image.LANCZOS)
    im.save(dst / f'{i:03d}.png'); (dst / f'{i:03d}.txt').write_text('a photo of sks dog')
print('dataset:', len(list(dst.glob('*.png'))), 'images ->', dst)
EOF
fi

# 3. ComfyUI headless
python "$COMFY/main.py" --listen 127.0.0.1 --port "$PORT" --disable-auto-launch > "$OUT/comfyui.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/system_stats" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "ComfyUI exited, see $OUT/comfyui.log"; tail -30 "$OUT/comfyui.log"; exit 1; }
  sleep 2
done
grep -i "gcmp\|training-factory" "$OUT/comfyui.log" || true
if grep -q "IMPORT FAILED.*training-factory" "$OUT/comfyui.log"; then
  echo "The GCMP node failed to import; see $OUT/comfyui.log"; exit 1
fi

[[ ${OFFLOAD:-0} == 1 ]] && MODEL_ARGS+=(--offloading)
python "$REPO/comfyui/run_comfyui_test.py" --comfy_dir "$COMFY" --url "http://127.0.0.1:$PORT" \
  "${MODEL_ARGS[@]}" --dataset "$DS_NAME" --prompts "$REPO/training/diffusion/dog_prompts.txt" \
  --seeds "${SEEDS:-0,1}" --cases "${CASES:-gcmp,lora16,lora32}" --steps "${STEPS:-400}" \
  --gcmp_lr "${GCMP_LR:-1e-4}" --lora_lr "${LORA_LR:-5e-4}" --out "$OUT" \
  || { echo "### test failed; last lines of $OUT/comfyui.log:"; tail -40 "$OUT/comfyui.log"; exit 1; }

cols=(base="$OUT/base")
for c in $(echo "${CASES:-gcmp,lora16,lora32}" | tr ',' ' '); do c=${c//@/_lr}; cols+=("$c=$OUT/$c"); done
python "$REPO/training/diffusion/make_grid.py" --out "$OUT/compare.jpg" "${cols[@]}"
echo "done: $OUT/summary.md, $OUT/compare.jpg"
