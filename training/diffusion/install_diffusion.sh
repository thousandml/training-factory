#!/usr/bin/env bash
# Adds MOSS-Image support to an environment set up with ./install.sh.
# Installs DiffSynth-Studio without its dependencies so torch, transformers and
# the CQ/GCMP stack stay exactly as install.sh pinned them.
set -euo pipefail

# The commit these scripts were written and tested against.
DIFFSYNTH_REF=${DIFFSYNTH_REF:-f690e468dcb7d4ca213581c5c6cb70a6b07847d0}
python -m pip install --no-deps "git+https://github.com/modelscope/DiffSynth-Studio.git@${DIFFSYNTH_REF}"
python -m pip install modelscope ftfy pandas imageio

if ! python -c 'import torchvision' 2>/dev/null; then
  cuda=$(python -c 'import torch; print(torch.version.cuda.replace(".", "")[:3])')
  tv=$(python - <<'PY'
import torch
major, minor = (int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
print(f'0.{minor + 15}')   # torchvision 0.(N+15) pairs with torch 2.N
PY
)
  echo "installing torchvision ${tv}.* for torch $(python -c 'import torch;print(torch.__version__)') (cu${cuda})"
  python -m pip install --no-deps "torchvision==${tv}.*" --index-url "https://download.pytorch.org/whl/cu${cuda}"
fi

python - <<'PY'
import transformers, torch, torchvision
from transformers import Qwen3_5TextModel  # MOSS-Image text encoder
import diffsynth.pipelines.moss_image
print(f'ok: torch {torch.__version__}, torchvision {torchvision.__version__}, transformers {transformers.__version__}')
PY
python training/diffusion/test_moss_gcmp.py
