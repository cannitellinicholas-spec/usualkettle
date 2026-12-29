#!/usr/bin/env bash
set -eu
: "${1:?engine source}" "${2:?m06/bin}"
root=$(cd "$1" && pwd)
lib=$(cd "$2" && pwd)
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O3 -mf16c -ffp-contract=off -Wall -Wextra -Werror -I"$root/include" -I"$root/ggml/include" run.cpp -L"$lib" -Wl,-rpath,"$lib" -Wl,-rpath-link,"$lib" -lllama -lggml -lggml-base -o codec_probe
