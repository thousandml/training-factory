#!/usr/bin/env bash
# Storage, VRAM and speed of GCMP vs LoRA on MOSS-Image, using adapters you already trained.
#
#   bash training/diffusion/run_adapter_benchmark.sh               # uses runs/moss_compare
#   SRC=runs/moss_multi bash training/diffusion/run_adapter_benchmark.sh
#
# Generates the same prompts and seeds with: base, LoRA r=16 and r=32 (fused, DiffSynth's
# default), GCMP as separate layers, GCMP merged into the weights, and GCMP merged at 0.7
# strength. Writes $OUT/benchmark.md with, for each: file size on disk, extra VRAM while
# generating, load/merge time, seconds per image and peak VRAM; plus how close merged GCMP
# is to unmerged GCMP (should be practically identical).
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC=${SRC:-runs/moss_compare}
OUT=${OUT:-runs/adapter_bench}
PROMPTS=${PROMPTS:-training/diffusion/dog_prompts.txt}
SEEDS=${SEEDS:-0,1}
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}

adapter() { python -c "import json;print(json.load(open('$SRC/$1/train_summary.json'))['final_adapter'])"; }
G=$(adapter gcmp); L16=$(adapter lora16); L32=$(adapter lora32)
echo "GCMP: $G"; echo "LoRA r=16: $L16"; echo "LoRA r=32: $L32"

gen() {  # gen <name> [flags...]
  local name=$1; shift
  if [[ -f $OUT/$name/timing.json ]]; then echo "### $name: done"; return; fi
  echo "### $name"
  python training/diffusion/generate_moss_image.py --prompts "$PROMPTS" --seeds "$SEEDS" --out "$OUT/$name" "$@"
}
gen base
gen lora16 --lora "$L16"
gen lora32 --lora "$L32"
gen gcmp_layers --gcmp "$G"
gen gcmp_merged --gcmp "$G" --merge
gen gcmp_merged_s07 --gcmp "$G:0.7" --merge

python training/diffusion/compare_samples.py --ref gcmp_layers="$OUT/gcmp_layers" \
  gcmp_merged="$OUT/gcmp_merged" gcmp_merged_s07="$OUT/gcmp_merged_s07" base="$OUT/base" \
  --out "$OUT/merged_vs_layers.md"

python training/diffusion/make_grid.py --max_rows 12 --out "$OUT/compare.jpg" \
  base="$OUT/base" lora16="$OUT/lora16" lora32="$OUT/lora32" gcmp_merged="$OUT/gcmp_merged" \
  gcmp_s0.7="$OUT/gcmp_merged_s07"

python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = [('base', 'Base model'), ('lora16', 'LoRA r=16 (fused)'), ('lora32', 'LoRA r=32 (fused)'),
        ('gcmp_layers', 'GCMP, separate layers'), ('gcmp_merged', 'GCMP, merged'),
        ('gcmp_merged_s07', 'GCMP, merged at 0.7')]
lines = ['| Case | File on disk (MB) | 100 adapters on disk (GB) | Extra VRAM while generating (MB) | '
         'Load / merge (s) | Seconds per image | Peak VRAM (GB) |', '|---|---:|---:|---:|---:|---:|---:|']
for key, label in rows:
    f = out / key / 'timing.json'
    if not f.exists():
        continue
    t = json.loads(f.read_text())
    size = t.get('size_mb')
    lines.append(f"| {label} | {size if size is not None else '-'} | "
                 f"{round(size * 100 / 1000, 2) if size else '-'} | {t.get('adapter_vram_mb', '-')} | "
                 f"{t.get('load_seconds', '-')} | {t.get('seconds_per_image', '-')} | {t.get('peak_vram_gb', '-')} |")
text = '\n'.join(lines)
(out / 'benchmark.md').write_text(text + '\n')
print(text)
EOF
echo "done: $OUT/benchmark.md, $OUT/merged_vs_layers.md, $OUT/compare.jpg"
