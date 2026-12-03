#!/usr/bin/env bash
# GPU check of the multi-GPU modes on a machine with 2+ GPUs (about 15 minutes).
# Trains a small model for a few steps in each mode with each trainer, then compares the losses.
#
#   bash training/test_multi_gpu.sh
#   CQ_MODEL=./models/Qwen3.8-27B-CQ-4bit bash training/test_multi_gpu.sh   # also test the CQ trainer
#
# Options: MODEL (16-bit model, default Qwen/Qwen3-1.7B), STEPS (20), NGPU (all visible), OUT.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
STEPS=${STEPS:-20}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
OUT=${OUT:-../runs/multi_gpu_test}
DATA=examples/alpaca_train.jsonl
[[ $NGPU -ge 2 ]] || { echo "needs 2+ GPUs (found $NGPU)"; exit 1; }
mkdir -p "$OUT"
COMMON=(--train-data "$DATA" --max-steps "$STEPS" --batch-size 2 --grad-accum 2 --save-steps 1000 --seed 1)

run() {  # name, then the command
  local name=$1; shift
  echo "### $name"
  if "$@" > "$OUT/$name.log" 2>&1; then echo "    ok"; else echo "    FAILED (see $OUT/$name.log)"; tail -5 "$OUT/$name.log"; fi
}

# 16-bit GCMP: one GPU (Unsloth), data parallel, split
run bf16_gcmp_single   python train_unsloth_16bit_gcmp.py --model "$MODEL" "${COMMON[@]}" --output "$OUT/bf16_gcmp_single"
run bf16_gcmp_ddp      torchrun --nproc_per_node="$NGPU" train_unsloth_16bit_gcmp.py --model "$MODEL" "${COMMON[@]}" --output "$OUT/bf16_gcmp_ddp"
run bf16_gcmp_split    python train_unsloth_16bit_gcmp.py --split-model --model "$MODEL" "${COMMON[@]}" --output "$OUT/bf16_gcmp_split"
run bf16_lora_split    python train_unsloth_16bit_lora.py --split-model --model "$MODEL" "${COMMON[@]}" --output "$OUT/bf16_lora_split"
# NF4 (quantized on load from the 16-bit model in the Hugging Face path)
run nf4_gcmp_ddp       torchrun --nproc_per_node="$NGPU" train_unsloth_nf4.py --adapter gcmp --model "$MODEL" "${COMMON[@]}" --output "$OUT/nf4_gcmp_ddp"
run nf4_gcmp_split     python train_unsloth_nf4.py --adapter gcmp --split-model --model "$MODEL" "${COMMON[@]}" --output "$OUT/nf4_gcmp_split"
run nf4_lora_split     python train_unsloth_nf4.py --adapter lora --split-model --model "$MODEL" "${COMMON[@]}" --output "$OUT/nf4_lora_split"
# CQ trainer (needs a local CQ checkpoint)
if [[ -n ${CQ_MODEL:-} ]]; then
  CQ=(--model "$CQ_MODEL" --data "$DATA" --max-steps "$STEPS" --batch-size 1 --grad-accum 4 --kernel-module cq.cq_kernels --adapter gcmp --text-only)
  run cq_gcmp_single python train.py "${CQ[@]}" --output "$OUT/cq_gcmp_single"
  run cq_gcmp_ddp    torchrun --nproc_per_node="$NGPU" train.py "${CQ[@]}" --output "$OUT/cq_gcmp_ddp"
  run cq_gcmp_split  python train.py --split-model "${CQ[@]}" --output "$OUT/cq_gcmp_split"
fi

python - "$OUT" <<'PY'
import glob, json, os, re, sys
out = sys.argv[1]
print(f"\n{'run':<18} {'adapter file':<14} {'first loss':>10} {'last loss':>10}  GPU memory per GPU")
for log in sorted(glob.glob(f'{out}/*.log')):
    name = os.path.basename(log)[:-4]
    text = open(log, errors='ignore').read()
    losses = [float(x) for x in re.findall(r"'loss': '?([0-9.]+)", text)]
    files = glob.glob(f'{out}/{name}/**/adapter_model.safetensors', recursive=True)
    mem = sorted(set(re.findall(r'GPU \d+: \d+ blocks', text)))
    print(f"{name:<18} {'yes' if files else 'MISSING':<14} {losses[0] if losses else '-':>10} "
          f"{losses[-1] if losses else '-':>10}  {', '.join(mem)}")
print('\nExpect: every run has an adapter file; losses go down; data-parallel and split runs start near the one-GPU loss.')
PY
