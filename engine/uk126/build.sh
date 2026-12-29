#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${1:?supply path to engine source}" "${2:?supply path to build-engine/bin}"
lib=$(cd "$2" && pwd)
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$1/include" -I"$1/ggml/include" probe.cpp -L"$lib" -Wl,-rpath,"$lib" -Wl,-rpath-link,"$lib" -lllama -lggml -lggml-base -o probe
