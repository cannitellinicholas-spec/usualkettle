#!/usr/bin/env bash
set -euo pipefail
engine=$(cd "$1" && pwd)
cd "$(dirname "$0")"
scratch=$(mktemp -d "$PWD/.slotcheck.XXXXXXXX")
trap 'rm -f "$scratch"/common.h "$scratch"/test0 "$scratch"/test1; rmdir "$scratch"' EXIT
for patched in 0 1;do
    if [[ "$patched" == 1 ]]; then
        python3 -B prepare.py "$engine" "$scratch/common.h"
    fi
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -DPATCHED=$patched -I"$scratch" -I"$engine/common" -I"$engine/include" -I"$engine/ggml/include" -I"$engine/vendor" verify.cpp -o "$scratch/test$patched"
    "$scratch/test$patched"
done
