#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="$(cd "${1:?libdir}" && pwd)"
model="${2:?fixed model}"
out="${3:?new directory}"
mkdir "$out"
dir="$(cd "$(dirname "$0")" && pwd)"
flags=(-O3 -std=c++20 -mavx2 -mfma -mf16c -mno-avx512f -mno-avxvnni -mno-gfni)
links=(-L"$LD_LIBRARY_PATH" -lggml-cpu -lggml-base -pthread)
"${CXX:-c++}" "${flags[@]}" "$dir/mix.cpp" "${links[@]}" -o "$out/products"
"$out/products" "$model" "$dir/shape.txt" "$out/profile.csv" > "$out/heldout.csv"
sed '/^int main(/,$d' "$dir/mix.cpp" >"$out/shared.inc"
python3 - "$dir/ffn_shape.txt" "$out" <<'PY'
import csv,sys,statistics
from pathlib import Path
p=Path(sys.argv[2])
lines=Path(sys.argv[1]).read_text().splitlines()
samples=list(csv.DictReader((p/'profile.csv').open()))
if len(samples)!=432:raise ValueError('incomplete profile')
for i,kind in enumerate(('P','E')):
 lines[11+i]=' '.join(str(statistics.median(float(r['us_per_task'])for r in samples if r['core']==kind and int(r['class'])==c))for c in range(8))
(p/'local.txt').write_text('\n'.join(lines)+'\n')
PY
"${CXX:-c++}" "${flags[@]}" -I"$out" -I"$dir" "$dir/ffn.cpp" "${links[@]}" -o "$out/ffn"
"$out/ffn" "$model" "$out/local.txt" > "$out/ffn.csv"
python3 -B "$dir/compare.py" "$out"
