#!/usr/bin/env bash
# Fact-recall test: does the adapter store a fact, or only the sentence it was trained on?
#
# Data (training/examples/recall, made by make_recall_data.py with its defaults):
# 300 invented product codes, each with an invented price, that the base model cannot guess.
# Training uses 5 phrasings per fact. Scoring uses paraphrased questions never seen in training:
# "val" paraphrases pick each method's learning rate, "test" paraphrases are the reported result.
# 100 never-trained codes check for made-up prices. Same base, data, steps and batch for every run.
#
#   bash training/run_recall.sh                         # all runs below, then the summary
#   RUNS="gcmp_2e-5 lora16_1e-4" bash training/run_recall.sh
#   STEPS=200 RUNS="gcmp_2e-5" bash training/run_recall.sh   # quick smoke test
#
# Run names are <method>_<lr>; method is gcmp, or lora<rank> (alpha = rank, dropout 0).
set -uo pipefail

ROOT=${ROOT:-$PWD}
MODEL=${MODEL:-${CQ_MODEL:-$ROOT/models/Qwen3.8-27B-CQ-4bit}}
DATA=${DATA:-$ROOT/training/examples/recall}
OUT=${OUT:-$ROOT/recall}
RUNS=${RUNS:-"gcmp_2e-5 gcmp_1e-4 lora16_1e-4 lora16_2e-4 lora64_1e-4"}
STEPS=${STEPS:-1000}                 # 1,500 rows, effective batch 16 -> about 10 epochs
BATCH=${BATCH:-8}; ACCUM=${ACCUM:-2}; MAXLEN=${MAXLEN:-256}; SEED=${SEED:-42}
TARGETS=${TARGETS:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}
PORT=${PORT:-8011}
T=$ROOT/training
mkdir -p "$OUT/adapters" "$OUT/results" "$OUT/logs"

# ---- checks before a long run
[[ -f $MODEL/config.json ]] || { echo "!! no model at MODEL=$MODEL (set CQ_MODEL or MODEL to the CQ checkpoint folder)"; exit 1; }
[[ -f $DATA/train.jsonl ]] || { echo "!! no data at DATA=$DATA"; exit 1; }
python -c "import cq.cq_kernels" 2>/dev/null || { echo "!! cq.cq_kernels does not import (see README step 1)"; exit 1; }

# ---- train
for run in $RUNS; do
  dir=$OUT/adapters/$run
  [[ -f $dir/adapter_config.json ]] && { echo "== $run: already trained"; continue; }
  m=${run%_*}; lr=${run##*_}
  if [[ $m == gcmp ]]; then
    kind=(--adapter gcmp --gcmp-scale 1.0)
  elif [[ $m == lora* ]]; then
    r=${m#lora}; kind=(--adapter lora --rank "$r" --alpha "$r" --lora-dropout 0)
  else
    echo "!! unknown run $run (use gcmp_<lr> or lora<rank>_<lr>)"; continue
  fi
  echo "== $run: training ($STEPS steps, lr $lr)"
  python "$T/train.py" --model "$MODEL" --data "$DATA/train.jsonl" --kernel-module cq.cq_kernels \
    --targets "$TARGETS" --batch-size "$BATCH" --grad-accum "$ACCUM" --max-length "$MAXLEN" \
    --max-steps "$STEPS" --learning-rate "$lr" --seed "$SEED" --comparison-logs --benchmark \
    "${kind[@]}" --output "$dir" > "$OUT/logs/train_$run.log" 2>&1 \
    || { echo "!! $run: training failed. Last lines of $OUT/logs/train_$run.log:"
         tail -n 25 "$OUT/logs/train_$run.log" | sed 's/^/   | /'; continue; }
done

# ---- serve and score (GCMP and LoRA adapters need separate servers)
wait_up() {
  for _ in $(seq 1 "${WAIT_TRIES:-360}"); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || return 1
    sleep 10
  done
  return 1
}

serve_and_score() {  # group, then run names
  local group=$1; shift
  local names=() run
  for run in "$@"; do [[ -f $OUT/adapters/$run/adapter_config.json ]] && names+=("$run"); done
  if (( ${#names[@]} == 0 )); then echo "== $group: no trained adapters, skipping"; return 0; fi
  local envs=() args=() rank=8
  if [[ $group == gcmp ]]; then
    python - "$OUT" "${names[@]}" > "$OUT/gcmp_adapters.json" <<'PY'
import json, sys
print(json.dumps({n: f'{sys.argv[1]}/adapters/{n}' for n in sys.argv[2:]}, indent=1))
PY
    envs=(CQ_GCMP_ADAPTERS="$OUT/gcmp_adapters.json" VLLM_USE_V2_MODEL_RUNNER=0)
    names=(base "${names[@]}")                     # score the base model on the same server
  else
    for run in "${names[@]}"; do r=${run%_*}; r=${r#lora}; while (( rank < r )); do rank=$((rank * 2)); done; done
    args=(--enable-lora --max-lora-rank "$rank" --max-loras "${#names[@]}" --max-cpu-loras "${#names[@]}"
          --lora-modules $(for n in "${names[@]}"; do printf '%s=%s ' "$n" "$OUT/adapters/$n"; done))
  fi
  echo "== serving $group: ${names[*]}"
  env -u CQ_GCMP_ADAPTERS -u CQ_GCMP_ADAPTER CQ_MODEL_DIR="$MODEL" "${envs[@]}" \
    vllm serve "$MODEL" --quantization cq --served-model-name base --max-model-len 1024 \
      --gpu-memory-utilization "${GPU_UTIL:-0.85}" --port "$PORT" "${args[@]}" > "$OUT/logs/serve_$group.log" 2>&1 &
  local pid=$!
  if wait_up $pid; then
    python "$T/eval_recall.py" score --url "http://localhost:$PORT" --data "$DATA" \
      --models "$(IFS=,; echo "${names[*]}")" --out "$OUT/results/$group.json"
  else
    echo "!! $group: server failed. Last lines of $OUT/logs/serve_$group.log:"
    tail -n 25 "$OUT/logs/serve_$group.log" | sed 's/^/   | /'
  fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5
}

gcmp_runs=(); lora_runs=()
for run in $RUNS; do [[ $run == gcmp_* ]] && gcmp_runs+=("$run") || lora_runs+=("$run"); done
serve_and_score gcmp "${gcmp_runs[@]}"
serve_and_score lora "${lora_runs[@]}"

compgen -G "$OUT/results/*.json" >/dev/null || { echo "!! no results to summarize"; exit 1; }
python "$T/eval_recall.py" summary "$OUT/results/*.json" --output "$OUT/summary.md"
echo "Summary: $OUT/summary.md   Every reply: $OUT/results/<group>.json"
