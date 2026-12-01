#!/usr/bin/env bash
# GCMP vs LoRA r=16 vs LoRA r=32 on MOSS-Image-Base, same data, layers and settings.
#
#   DATA=data/mydata bash training/diffusion/run_moss_compare.sh
#
# DATA must contain metadata.csv (columns: image, prompt) and the images.
# Optional: EVAL=data/myeval (held-out images + metadata.csv), PROMPTS=prompts.txt,
# EPOCHS, LR, OUT, CASES ("gcmp lora16 lora32"), GRID_ROWS, and any extra training flags in EXTRA.
# GCMP samples are generated merged into the weights (MERGE=1, default): same images, base speed.
# MERGE=0 keeps GCMP as separate layers.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:?set DATA to a folder with metadata.csv and images}
EVAL=${EVAL:-}
OUT=${OUT:-runs/moss_compare}
EPOCHS=${EPOCHS:-5}
LR=${LR:-1e-4}
REPEAT=${REPEAT:-50}
CASES=${CASES:-"gcmp lora16 lora32"}
PROMPTS=${PROMPTS:-training/diffusion/example_prompts.txt}
SEEDS=${SEEDS:-0,1}
EXTRA=${EXTRA:-}
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}

for d in "$DATA" ${EVAL:+"$EVAL"}; do
  if [[ ! -f $d/metadata.csv ]]; then
    echo "ERROR: $d/metadata.csv not found."
    echo "Build a dataset first, e.g.:"
    echo "  python training/diffusion/prepare_moss_data.py --hf_dataset diffusers/dog-example --caption 'a photo of sks dog' --out data/dog"
    echo "  DATA=data/dog/train EVAL=data/dog/eval PROMPTS=training/diffusion/dog_prompts.txt bash training/diffusion/run_moss_compare.sh"
    exit 1
  fi
done

common=(--dataset_base_path "$DATA" --dataset_metadata_path "$DATA/metadata.csv"
        --dataset_repeat "$REPEAT" --max_pixels 1048576 --num_epochs "$EPOCHS"
        --learning_rate "$LR" --use_gradient_checkpointing --dataset_num_workers 4)
[[ -n $EVAL ]] && common+=(--eval_base_path "$EVAL" --eval_metadata_path "$EVAL/metadata.csv")

for c in $CASES; do
  case $c in
    gcmp)   args=(--adapter gcmp) ;;
    lora16) args=(--adapter lora --lora_rank 16) ;;
    lora32) args=(--adapter lora --lora_rank 32) ;;
    *) echo "unknown case $c"; exit 1 ;;
  esac
  if [[ -f $OUT/$c/train_summary.json ]]; then echo "### $c: already trained"; continue; fi
  echo "### training $c"
  accelerate launch training/diffusion/train_moss_image.py "${args[@]}" "${common[@]}" \
      --output_path "$OUT/$c" $EXTRA
done

echo "### sampling"
if [[ ! -f $OUT/samples/base/timing.json ]]; then
  python training/diffusion/generate_moss_image.py --prompts "$PROMPTS" --seeds "$SEEDS" --out "$OUT/samples/base"
fi
cols=(base="$OUT/samples/base")
for c in $CASES; do
  last=$(python -c "import json;print(json.load(open('$OUT/$c/train_summary.json'))['final_adapter'])")
  if [[ $c == gcmp ]]; then flag=(--gcmp "$last"); [[ ${MERGE:-1} == 1 ]] && flag+=(--merge); else flag=(--lora "$last"); fi
  if [[ ! -f $OUT/samples/$c/timing.json ]]; then
    python training/diffusion/generate_moss_image.py --prompts "$PROMPTS" --seeds "$SEEDS" \
        --out "$OUT/samples/$c" "${flag[@]}"
  fi
  cols+=("$c=$OUT/samples/$c")
done
python training/diffusion/make_grid.py --max_rows "${GRID_ROWS:-12}" --out "$OUT/compare.jpg" "${cols[@]}"

echo "### training summary"
python - "$OUT" $CASES <<'EOF'
import json, sys
from pathlib import Path
out, cases = Path(sys.argv[1]), sys.argv[2:]
keys = ['trainable_params', 'adapter_size_mb', 'seconds_per_step', 'peak_gpu_gb', 'eval_flow_loss']
lines = ['| Case | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
for c in cases:
    s = json.loads((out / c / 'train_summary.json').read_text())
    lines.append(f'| {c} | ' + ' | '.join(str(s.get(k, '-')) for k in keys) + ' |')
text = '\n'.join(lines)
(out / 'summary.md').write_text(text + '\n')
print(text)
EOF
echo "done: $OUT/compare.jpg, $OUT/compare.md, $OUT/summary.md"
