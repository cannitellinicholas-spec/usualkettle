#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python3 - <<'PY'
from tempfile import TemporaryDirectory
import subprocess as sp
import os
with TemporaryDirectory(dir='.') as t:
    exe = t + '/test_gates'
    sp.run([os.environ.get("CXX","c++"), "-std=c++17","-Wall","-Wextra","-Werror","-O2","test_gates.cpp","-o",exe],check=True)
    sp.run([exe],check=True)
PY
python3 -B test_analysis.py
# The standalone probe distribution omits the local ledger integration.
if [[ -f test_credit.py ]]; then python3 -B test_credit.py; fi
