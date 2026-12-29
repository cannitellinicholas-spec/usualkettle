#!/usr/bin/env bash
set -eu
src=$(cd "$1" && pwd)
lib=$(cd "$2" && pwd)
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O0 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" text.cpp -L"$lib" -Wl,-rpath,"$lib" -Wl,-rpath-link,"$lib" -lllama -lggml -lggml-base -o spec_text
