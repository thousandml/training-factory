#!/usr/bin/env bash
# Adds MOSS-Image (image model) support to an environment set up with ./install.sh.
#
#   bash training/diffusion/install_diffusion.sh            # after ./install.sh
#   WITH_DIFFUSION=1 ./install.sh                            # or as part of install.sh
#
# Rules that keep it compatible with install.sh:
#   * DiffSynth-Studio is installed with --no-deps, so it can't touch torch,
#     transformers, vLLM or the CQ/GCMP stack.
#   * Every other install runs under a constraints file that freezes the
#     packages install.sh pins (torch, transformers, numpy, ...), so pip
#     fails instead of silently replacing them.
#   * All of DiffSynth's declared dependencies end up installed, so
#     install.sh's `pip check` stays clean.
set -euo pipefail
cd "$(dirname "$0")/../.."

# The DiffSynth-Studio commit these scripts were written and tested against.
DIFFSYNTH_REF=${DIFFSYNTH_REF:-f690e468dcb7d4ca213581c5c6cb70a6b07847d0}

echo "[diffusion 1/4] Freezing the versions install.sh set up..."
CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
python - "$CONSTRAINTS" <<'PY'
import sys
from importlib.metadata import version, PackageNotFoundError
frozen = ['torch', 'torchvision', 'torchaudio', 'triton', 'transformers', 'tokenizers',
          'huggingface-hub', 'numpy', 'accelerate', 'peft', 'safetensors', 'vllm', 'xformers',
          'diffusers', 'bitsandbytes', 'unsloth', 'unsloth-zoo', 'trl', 'pillow']
lines = []
for name in frozen:
    try:
        lines.append(f'{name}=={version(name)}')
    except PackageNotFoundError:
        pass
open(sys.argv[1], 'w').write('\n'.join(lines) + '\n')
print('  ' + ', '.join(lines))
PY

echo "[diffusion 2/4] Installing DiffSynth-Studio (no dependency changes)..."
python -m pip install --no-deps "git+https://github.com/modelscope/DiffSynth-Studio.git@${DIFFSYNTH_REF}"
# DiffSynth's remaining declared dependencies. None of them pull torch/transformers;
# the constraints file makes sure of it. entropack/dahuffman are only used by an
# optional DiffSynth quantizer, but installing them keeps `pip check` clean.
python -m pip install -c "$CONSTRAINTS" modelscope ftfy pandas imageio imageio-ffmpeg einops
python -m pip install -c "$CONSTRAINTS" --no-deps entropack dahuffman

if ! python -c 'import torchvision' 2>/dev/null; then
  echo "ERROR: torchvision is missing. install.sh normally gets it through vLLM."
  echo "Install the torchvision build that matches $(python -c 'import torch;print(torch.__version__)') and rerun."
  exit 1
fi

echo "[diffusion 3/4] Checking the environment..."
python -m pip check
python - <<'PY'
import torch, torchvision, transformers
from transformers import Qwen3_5TextModel  # noqa: F401  MOSS-Image text encoder
import diffsynth.pipelines.moss_image  # noqa: F401
print(f'  torch {torch.__version__}, torchvision {torchvision.__version__}, transformers {transformers.__version__}')
PY

if [[ "${SKIP_TEST:-0}" != 1 ]]; then
  echo "[diffusion 4/4] GCMP self-test on a tiny MOSS-Image model (CPU)..."
  python training/diffusion/test_moss_gcmp.py
else
  echo "[diffusion 4/4] Self-test skipped (SKIP_TEST=1)"
fi
echo "MOSS-Image support installed."
