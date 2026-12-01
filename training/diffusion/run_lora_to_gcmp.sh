#!/usr/bin/env bash
# Convert an existing LoRA into a GCMP adapter, without the LoRA's training data.
#
#   LORA=path/to/lora.safetensors bash training/diffusion/run_lora_to_gcmp.sh
#
# A LoRA and a GCMP adapter learn the same behaviour through different weights, so the
# conversion copies behaviour, not weights: the LoRA (teacher) generates images for a set of
# prompts, and GCMP is trained on them. Then both generate held-out prompts they never saw
# during conversion, and compare_samples.py measures how close the GCMP images are to the
# LoRA images (and how far the base model is, for scale).
#
# TEACH_PROMPTS: prompts that cover what the LoRA is used for (its trigger in many scenes and
#   styles) plus a few plain prompts. More prompts and seeds = a closer copy.
# TEST_PROMPTS: different prompts, used only to check the result.
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC=${SRC:-runs/moss_compare}
LORA=${LORA:-$(python -c "import json;print(json.load(open('$SRC/lora32/train_summary.json'))['final_adapter'])")}
NAME=${NAME:-$(basename "$(dirname "$LORA")")}
OUT=${OUT:-runs/lora_to_gcmp/$NAME}
TEACH_PROMPTS=${TEACH_PROMPTS:-training/diffusion/dog_distill_prompts.txt}
TEACH_SEEDS=${TEACH_SEEDS:-0,1}
TEST_PROMPTS=${TEST_PROMPTS:-training/diffusion/dog_prompts.txt}
TEST_SEEDS=${TEST_SEEDS:-0,1}
REPEAT=${REPEAT:-8}
LR=${LR:-1e-4}
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}
echo "LoRA: $LORA -> $OUT"

# 1. the LoRA generates the teaching images
if [[ ! -f $OUT/teacher/timing.json ]]; then
  python training/diffusion/generate_moss_image.py --lora "$LORA" --prompts "$TEACH_PROMPTS" \
    --seeds "$TEACH_SEEDS" --out "$OUT/teacher"
fi
[[ -f $OUT/data/train/metadata.csv ]] || \
  python training/diffusion/make_distill_data.py --samples "$OUT/teacher" --out "$OUT/data"

# 2. train GCMP on them (same trainer and layers as always), then 3. test on new prompts
DATA=$OUT/data/train EVAL=$OUT/data/eval OUT=$OUT/train CASES=gcmp EPOCHS=1 REPEAT=$REPEAT LR=$LR \
  PROMPTS=$TEST_PROMPTS SEEDS=$TEST_SEEDS bash training/diffusion/run_moss_compare.sh
if [[ ! -f $OUT/test_lora/timing.json ]]; then
  python training/diffusion/generate_moss_image.py --lora "$LORA" --prompts "$TEST_PROMPTS" \
    --seeds "$TEST_SEEDS" --out "$OUT/test_lora"
fi
python training/diffusion/compare_samples.py --ref lora="$OUT/test_lora" \
  gcmp_from_lora="$OUT/train/samples/gcmp" base="$OUT/train/samples/base" --out "$OUT/fidelity.md"
python training/diffusion/make_grid.py --out "$OUT/compare.jpg" \
  base="$OUT/train/samples/base" lora="$OUT/test_lora" gcmp_from_lora="$OUT/train/samples/gcmp"

G=$(python -c "import json;print(json.load(open('$OUT/train/gcmp/train_summary.json'))['final_adapter'])")
python - "$LORA" "$G" <<'EOF'
import sys
sys.path.insert(0, 'training/diffusion')
from moss_gcmp import file_size_mb
a, b = file_size_mb(sys.argv[1]), file_size_mb(sys.argv[2])
print(f'LoRA {a:.1f} MB -> GCMP {b:.1f} MB ({a / b:.0f}x smaller)')
EOF
echo "done: $OUT/fidelity.md, $OUT/compare.jpg, GCMP adapter: $G"
