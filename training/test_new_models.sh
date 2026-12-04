#!/usr/bin/env bash
# GPU check of Amazon Ergo and Inkling 2 Mini support on 1-2 H100/H200 (80 GB+).
#
#   bash training/test_new_models.sh ergo      # mini Ergo (random weights, real architecture): ~20 min
#   bash training/test_new_models.sh inkling   # real Inkling 2 Mini: download 20 GB, convert, quantize, train, serve
#   bash training/test_new_models.sh all
#
# The full Ergo (1.1T parameters, 2.2 TB in BF16) needs about 8x H200 to quantize and serve, so
# the Ergo test builds a small random Ergo with the same layer types and checkpoint layout and
# runs every step on it: convert -> CQ quantize -> CQ GCMP training -> 16-bit GCMP training -> serving.
# Options: WORK (default /workspace/new_models), STEPS (20), SKIP_16BIT=1 (skip the 16-bit and NF4
# runs, which need ~50 GB of GPU memory for Inkling 2 Mini: everything else fits on an A40).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
WORK=${WORK:-/workspace/new_models}
STEPS=${STEPS:-20}
DATA=$REPO/training/examples/alpaca_train.jsonl
WHICH=${1:-all}
mkdir -p "$WORK/logs"

# Ergo and Inkling 2 need Transformers 5.25+; install.sh pins an older one for vLLM 0.27.1.
if ! python -c "import transformers as t; t.ErgoForCausalLM; from transformers.models.inkling2_loop import modeling_inkling2_loop" 2>/dev/null; then
  echo "This Python has transformers $(python -c 'import transformers; print(transformers.__version__)'), without Ergo / Inkling 2."
  echo "Use a separate environment so the vLLM setup keeps its version:"
  echo "  python -m venv --system-site-packages /workspace/venv-new && source /workspace/venv-new/bin/activate"
  echo "  pip install 'transformers>=5.25' && bash training/test_new_models.sh $WHICH"
  exit 1
fi
export CQ_OUTPUT_ROOT=$WORK/quantized

step() {  # name, then the command; logs to $WORK/logs/<name>.log
  local name=$1; shift
  echo "### $name"
  if "$@" > "$WORK/logs/$name.log" 2>&1; then echo "    ok"; else echo "    FAILED (see $WORK/logs/$name.log)"; tail -15 "$WORK/logs/$name.log"; return 1; fi
}

pipeline() {  # name, BF16 folder
  local name=$1 bf16=$2 cq=$WORK/quantized/$1-CQ-4bit
  step "${name}_quantize" python quantize-model "$bf16" --output-dir "$cq" --quiet
  step "${name}_build" python build_convert_upload.py --model "$bf16" --quantized-model-dir "$cq" \
       --repo-id local/$name-CQ-4bit --no-upload
  step "${name}_inspect" python -c "import sys, json; sys.path.insert(0, 'training'); from inspect_checkpoint import inspect; \
r = inspect('$cq'); print(json.dumps({k: v for k, v in r.items() if k != 'plans'}, indent=1))"
  (cd training && step "${name}_cq_gcmp" python train.py --model "$cq" --data "$DATA" --max-steps "$STEPS" \
       --batch-size 1 --grad-accum 4 --adapter gcmp --output "$WORK/runs/${name}_cq_gcmp") || true
  if [[ ${SKIP_16BIT:-0} == 1 ]]; then echo "### ${name}_bf16_gcmp / ${name}_nf4_gcmp: skipped (SKIP_16BIT=1)"; else
  (cd training && step "${name}_bf16_gcmp" python train_unsloth_16bit_gcmp.py --model "$bf16" --train-data "$DATA" \
       --max-steps "$STEPS" --batch-size 1 --grad-accum 4 --save-steps 1000 --output "$WORK/runs/${name}_bf16_gcmp") || true
  (cd training && step "${name}_nf4_gcmp" python train_unsloth_nf4.py --adapter gcmp --model "$bf16" --train-data "$DATA" \
       --max-steps "$STEPS" --batch-size 1 --grad-accum 4 --save-steps 1000 --output "$WORK/runs/${name}_nf4_gcmp") || true
  fi
  # Serve the CQ model with the CQ-trained adapter and ask one question.
  (cd training && python serve_cq_hf.py --model "$cq" --adapter "$WORK/runs/${name}_cq_gcmp" \
       --port 8011 > "$WORK/logs/${name}_serve.log" 2>&1 &
   echo $! > "$WORK/serve.pid")
  echo "### ${name}_serve"
  for _ in $(seq 120); do curl -s localhost:8011/v1/models > /dev/null && break; sleep 5; done
  curl -s localhost:8011/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":40}' \
    | tee "$WORK/logs/${name}_serve_reply.json"; echo
  kill "$(cat "$WORK/serve.pid")" 2>/dev/null || true
}

ergo() {
  local orig=$WORK/mini-ergo-orig bf16=$WORK/mini-ergo-bf16
  step ergo_make python - "$orig" <<'PY'
import sys, torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, ErgoForCausalLM
src = snapshot_download('Amazon-FMR/Ergo-bf16', allow_patterns=['*.json', '*.jinja', 'tokenizer*', '*.model'])
cfg = AutoConfig.from_pretrained(src)
cfg.update(dict(hidden_size=1024, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2, head_dim=128,
                moe_intermediate_size=512, first_dense_intermediate_size=2048, shared_intermediate_size=1024,
                num_experts=16, num_experts_per_tok=4))
# Per-layer lists from the real config have one entry per layer of the full model: keep the first
# four (Ergo's pattern: 3 sliding-window + 1 global attention; a dense first layer, then MoE).
for key in ('layer_types', 'mlp_layer_types'):
    if getattr(cfg, key, None):
        setattr(cfg, key, list(getattr(cfg, key))[:cfg.num_hidden_layers])
print('layer types:', cfg.layer_types, getattr(cfg, 'mlp_layer_types', None))
for k in ('quantization_config',):
    if hasattr(cfg, k): delattr(cfg, k)
torch.manual_seed(0)
model = ErgoForCausalLM(cfg).to(torch.bfloat16)
model.save_pretrained(sys.argv[1], save_original_format=True)   # Amazon's released layout
AutoTokenizer.from_pretrained(src).save_pretrained(sys.argv[1])
print(sum(p.numel() for p in model.parameters()) / 1e9, 'B parameters')
PY
  step ergo_convert python tools/convert_to_bf16.py "$orig" "$bf16"
  grep -q '"mode": "stream"' "$bf16/conversion.json" && echo "    converted by streaming (as the 2.2 TB Ergo would be)"
  pipeline mini-ergo "$bf16"
}

inkling() {
  local bf16=$WORK/Inkling-2-Mini-bf16
  [[ -f $bf16/conversion.json ]] || step inkling_convert python tools/convert_to_bf16.py thinkingmachines/Inkling-2-Mini "$bf16"
  pipeline Inkling-2-Mini "$bf16"
}

case $WHICH in
  ergo) ergo ;;
  inkling) inkling ;;
  all) ergo; inkling ;;
  *) echo "usage: $0 [ergo|inkling|all]"; exit 2 ;;
esac

python - "$WORK" <<'PY'
import glob, os, re, sys
work = sys.argv[1]
print(f"\n{'run':<26} {'first loss':>10} {'last loss':>10}  adapter")
for log in sorted(glob.glob(f'{work}/logs/*_gcmp.log')):
    name = os.path.basename(log)[:-4]
    losses = [float(x) for x in re.findall(r"'loss': '?([0-9.]+)", open(log, errors='ignore').read())]
    ok = glob.glob(f'{work}/runs/{name}/**/adapter_model.safetensors', recursive=True)
    print(f"{name:<26} {losses[0] if losses else '-':>10} {losses[-1] if losses else '-':>10}  {'yes' if ok else 'MISSING'}")
print('\nMini Ergo has random weights: expect a high loss that still goes down. Inkling 2 Mini should start')
print('near 1-2 and fall; the CQ run should start close to the 16-bit run.')
PY
