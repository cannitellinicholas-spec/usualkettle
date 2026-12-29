#!/usr/bin/env bash
# Offline integration checks for the x86-64 CPU fork.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tree=$(cd "${1:?pass the patched llama.cpp directory}" && pwd)
python3 "$here/apply.py" --verify "$tree"
export PYTHONDONTWRITEBYTECODE=1
python3 "$here/tests/check_head.py" "$tree"
python3 "$here/tests/test_uk047_gguf_audit.py"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cd "$out"
cxx=${CXX:-c++}
flags=(-std=c++17 -fno-fast-math -mavx2 -mfma -mf16c -pthread)
for name in test_uk047_ssm_f32 test_uk112_ftz_guard test_uk112_subnormal_mxcsr; do
    "$cxx" "${flags[@]}" -O2 "$here/tests/$name.cpp" -o "$name"
    "./$name"
done
server="$tree/tools/server"
"$cxx" "${flags[@]}" -O2 -I "$server" "$here/tests/test_uk104_fp.cpp" "$server/slot-fingerprint.cpp" -o fingerprint
./fingerprint
cpu="$tree/ggml/src/ggml-cpu"
"$cxx" "${flags[@]}" -O0 -DKETTLE_TWOSTAGE_HEAD_TEST \
    -I "$tree/ggml/include" -I "$tree/ggml/src" -I "$cpu" \
    "$here/tests/test_uk166_mask.cpp" "$here/tests/uk166_mask_stubs.cpp" \
    "$cpu/kettle-twostage-head.cpp" -o mask
./mask
