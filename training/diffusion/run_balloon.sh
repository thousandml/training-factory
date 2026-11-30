#!/usr/bin/env bash
# Niche-concept test: latex balloons (heart, pear, over-inflated with a long neck, people holding
# them). Base models mostly draw round or foil balloons, so the adapter has to change what the
# model knows, not just add a subject. GCMP vs LoRA r=16 vs r=32, scored with yes/no questions.
#
#   bash training/diffusion/run_balloon.sh            # stage 1: download + caption, then stops
#   (look through data/balloon_raw/kept, delete anything wrong)
#   bash training/diffusion/run_balloon.sh            # stage 2: train, generate, score
#
# Your own photos: put them in data/balloon_raw/images (any names) and run with FETCH=0.
# Options (env): RAW, DATA, OUT, REPEAT (default 6), LR, CASES, MAX_PER_SHAPE, VLM,
#   BATCH_TEST=1 also trains GCMP and LoRA r=16 with gradient accumulation 4 (same number of
#   optimizer steps, 4x the images per step) into ${OUT}_ga4.
set -euo pipefail
cd "$(dirname "$0")/../.."

RAW=${RAW:-data/balloon_raw}
DATA=${DATA:-data/balloon}
OUT=${OUT:-runs/moss_balloon}
REPEAT=${REPEAT:-6}
CASES=${CASES:-gcmp lora16 lora32}
VLM=${VLM:-Qwen/Qwen2.5-VL-7B-Instruct}
P=training/diffusion/balloon_prompts
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}

# Stage 1: photos + captions
if [[ ! -f $RAW/review.csv ]]; then
  if [[ ${FETCH:-1} == 1 ]]; then
    python training/diffusion/fetch_openverse.py --out "$RAW" --per_query ${PER_QUERY:-60} \
      --query "latex balloon" --query "heart shaped latex balloon" --query "heart balloon" \
      --query "big latex balloon" --query "giant balloon" --query "inflated balloon close up" \
      --query "pear shaped balloon" --query "balloon knot" --query "person holding balloons" \
      --query "balloons party" --query "single red balloon" --query "colorful balloons"
  fi
  n=$(find "$RAW/images" -maxdepth 1 -type f 2>/dev/null | wc -l)
  if [[ $n -lt 2 ]]; then
    echo "ERROR: only $n images in $RAW/images. The download failed or got nothing."
    echo "Check access with: curl -sI 'https://api.openverse.org/v1/images/?q=balloon' | head -1"
    echo "Or put your own photos in $RAW/images and run again with FETCH=0."
    exit 1
  fi
  rm -rf "$RAW/kept"
  python training/diffusion/vlm_tools.py caption --images "$RAW/images" --out "$RAW/kept" \
    --model "$VLM" --max_per_shape ${MAX_PER_SHAPE:-40}
  echo
  echo "Now look through $RAW/kept (and $RAW/review.csv). Delete any image or caption that is"
  echo "wrong, fix captions in the .txt files if needed, then run this script again to train."
  exit 0
fi

# Stage 2: train, generate, score
if [[ ! -f $DATA/train/metadata.csv ]]; then
  python training/diffusion/prepare_moss_data.py --from_folder "$RAW/kept" --out "$DATA"
fi

D=$DATA
DATA=$D/train EVAL=$D/eval OUT=$OUT PROMPTS=$P.txt CASES="$CASES" \
  EPOCHS=${EPOCHS:-1} REPEAT=$REPEAT LR=${LR:-1e-4} GRID_ROWS=28 \
  bash training/diffusion/run_moss_compare.sh

cols=(base="$OUT/samples/base")
for c in $CASES; do cols+=("$c=$OUT/samples/$c"); done

if [[ ${BATCH_TEST:-0} == 1 ]]; then
  DATA=$D/train EVAL=$D/eval OUT=${OUT}_ga4 PROMPTS=$P.txt CASES="gcmp lora16" \
    EPOCHS=${EPOCHS:-1} REPEAT=$((REPEAT * 4)) LR=${LR:-1e-4} GRID_ROWS=28 \
    EXTRA="--gradient_accumulation_steps 4" \
    bash training/diffusion/run_moss_compare.sh
  cols+=(gcmp_ga4="${OUT}_ga4/samples/gcmp" lora16_ga4="${OUT}_ga4/samples/lora16")
fi

python training/diffusion/vlm_tools.py score --model "$VLM" --prompts $P.json \
  --out "$OUT/vlm_eval.md" "${cols[@]}"
echo "done: $OUT/compare.jpg, $OUT/summary.md, $OUT/vlm_eval.md"
