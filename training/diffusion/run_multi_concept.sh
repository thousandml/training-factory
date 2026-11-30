#!/usr/bin/env bash
# Multi-concept test: one adapter trained on several similar subjects (GCMP vs LoRA r=16 vs r=32),
# then solo / pair / class prompts and an automatic identity check (eval_multi_concept.py).
#
#   git clone --depth 1 https://github.com/google/dreambooth.git data/dreambooth
#   bash training/diffusion/run_multi_concept.sh
#
# Options (env): DATA (default data/multi), OUT, LR, REPEAT, EPOCHS, CASES, SEEDS, EXTRA.
# Default subjects: a fluffy corgi, a chow, a border collie and a grey cat. The three dogs are
# picked to look alike on purpose, that is where LoRA tends to blend identities.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:-data/multi}
DB=${DB:-data/dreambooth/dataset}
OUT=${OUT:-runs/moss_multi}

if [[ ! -f $DATA/prompts.json ]]; then
  if [[ ! -d $DB ]]; then
    git clone --depth 1 https://github.com/google/dreambooth.git "$(dirname "$DB")"
  fi
  python training/diffusion/prepare_multi_concept.py --out "$DATA" \
    --concept "sks dog=$DB/dog" \
    --concept "ohwx dog=$DB/dog2" \
    --concept "zwx dog=$DB/dog8" \
    --concept "pqv cat=$DB/cat2"
fi

# 17 training images x REPEAT 24 = ~400 steps (about 100 per subject, like the 200-step dog run
# had 50 per photo). Same settings for every adapter.
MC=$DATA
DATA=$MC/train EVAL=$MC/eval OUT=$OUT PROMPTS=$MC/prompts.txt \
  EPOCHS=${EPOCHS:-1} REPEAT=${REPEAT:-24} LR=${LR:-1e-4} GRID_ROWS=${GRID_ROWS:-24} \
  bash training/diffusion/run_moss_compare.sh

cols=(base="$OUT/samples/base")
for c in ${CASES:-gcmp lora16 lora32}; do cols+=("$c=$OUT/samples/$c"); done
python training/diffusion/eval_multi_concept.py --data "$MC" --out "$OUT/multi_concept_eval.md" "${cols[@]}"
echo "done: $OUT/compare.jpg, $OUT/summary.md, $OUT/multi_concept_eval.md"
