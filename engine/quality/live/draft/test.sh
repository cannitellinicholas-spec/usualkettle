#!/usr/bin/env bash
set -eu
src=$(cd "$1" && pwd)
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I"$src/common" -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" -fsyntax-only run.cpp head.cpp self.cpp ../external/run.cpp
python3 -B - "$src" <<'PY'
from tempfile import TemporaryDirectory
import subprocess as sp
import os,sys
with TemporaryDirectory(dir='.') as t:
    exe = t + '/test_proj'
    sp.run([os.environ.get("CXX","c++"),"-I"+sys.argv[1]+"/ggml/include","-std=c++17","-Wall","-Wextra","-O2","test_projection.cpp","-o",exe],check=True)
    sp.run([exe],check=True)
PY
python3 -B test_analysis.py
python3 -B test_head.py "$src"
