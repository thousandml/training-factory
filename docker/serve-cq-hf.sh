#!/usr/bin/env bash
# serve-cq MODEL [serve_cq_hf.py options...]
#
# MODEL is a Hugging Face repo id (downloaded once into $MODELS_DIR, default /models; mount a
# volume there to keep it between runs) or a local folder. Everything after MODEL goes to
# training/serve_cq_hf.py, e.g. --adapter /adapters/my-adapter --split-model --port 8000.
# --trust-remote-code is added automatically for models whose tokenizer is custom code (Qwen4).
set -euo pipefail

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  cat <<'USAGE'
Usage: serve-cq MODEL [options]

  MODEL   Hugging Face repo id (e.g. thousandml/Inkling-2-Mini-CQ-4bit) or a local folder

Options (passed to serve_cq_hf.py):
  --adapter DIR        serve with a GCMP adapter (mount it, e.g. -v $PWD/outputs:/adapters)
  --split-model        spread the model over all visible GPUs (Ergo needs this)
  --port N             default 8000
  --served-model-name  name reported by /v1/models

Example:
  docker run --rm --gpus all -p 8000:8000 -e HF_TOKEN -v cq-models:/models \
    thousandml/cq:4bit-hf serve-cq thousandml/Inkling-2-Mini-CQ-4bit
USAGE
  exit 0
fi

MODEL="$1"; shift
if [ -d "$MODEL" ]; then
  DIR="$MODEL"
else
  DIR="${MODELS_DIR:-/models}/$(basename "$MODEL")"
  echo "[serve-cq] downloading $MODEL to $DIR (skipped for files already there)"
  hf download "$MODEL" --local-dir "$DIR"
fi

EXTRA=()
if grep -qs '"auto_map"' "$DIR/tokenizer_config.json" "$DIR/processor_config.json" && \
   [[ " $* " != *" --trust-remote-code "* ]]; then
  echo "[serve-cq] the tokenizer is custom code: adding --trust-remote-code"
  EXTRA+=(--trust-remote-code)
fi
[[ " $* " == *" --served-model-name "* ]] || EXTRA+=(--served-model-name "$(basename "$MODEL")")

cd /opt/training-factory/training
exec python serve_cq_hf.py --model "$DIR" --host 0.0.0.0 "${EXTRA[@]}" "$@"
