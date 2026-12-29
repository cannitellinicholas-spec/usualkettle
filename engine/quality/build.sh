#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$1" && pwd)
lib=$(cd "$2" && pwd)
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I"$src/common" -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" quality.cpp -L"$lib" -Wl,-rpath-link,"$lib" -lllama-common -lllama -lggml -lggml-base -o quality
