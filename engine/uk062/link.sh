#!/usr/bin/env bash
set -euo pipefail
g=$1
b=$2
exe=${3:-oracle}
${CXX:-c++} -O2 -std=c++17 -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" parity.cpp \
  -L"$b/bin" -Wl,-rpath-link,"$b/bin" -lggml-cpu -lggml-base -pthread -o "$exe"
