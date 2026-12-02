#!/usr/bin/env bash
# Write SHA256SUMS for every compiled file in the repo (run before each release, then commit it).
#
#   bash tools/make_checksums.sh            # write SHA256SUMS
#   bash tools/make_checksums.sh --check    # verify the files you have against SHA256SUMS
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --check ]]; then
  sha256sum -c SHA256SUMS
  exit
fi
files=$(git ls-files '*.so' '*.pyd' '*.dll' '*.dylib' 2>/dev/null || true)
[[ -n $files ]] || files=$(find . -type f \( -name '*.so' -o -name '*.pyd' -o -name '*.dll' -o -name '*.dylib' \) \
                             -not -path './.git/*' | sed 's|^\./||')
for f in $files; do
  if [[ $(head -c 40 "$f") == "version https://git-lfs"* ]]; then
    echo "error: $f is a Git LFS placeholder, not the real file" >&2
    exit 1
  fi
done
echo "$files" | sort | xargs sha256sum > SHA256SUMS
echo "wrote SHA256SUMS ($(wc -l < SHA256SUMS) files)"
