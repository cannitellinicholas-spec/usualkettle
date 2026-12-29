"""Check the actual native-head comparison code without loading inference libraries."""
import array
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root=Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(dir=".") as td:
    d=Path(td)
    # Only compile the distribution comparator. This test does not run a model.
    s=Path('head.cpp').read_text()
    s=s[:s.index("struct Capture")]+s[s.index("static vector<int> top"):s.index('#include "centroid.h"')]
    s+='\nint main(){cout<<setprecision(10);compare("a","b");}\n'
    (d/"cmp.cpp").write_text(s)
    cmd=[os.environ.get("CXX","c++"),"-O2","-std=c++17","-Wall","-Wextra","-I."]
    for sub in ("common","include","ggml/include","vendor"):cmd.append("-I"+str(root/sub))
    subprocess.run(cmd+[str(d/"cmp.cpp"),"-o",str(d/"cmp")],check=True)
    a=array.array("f",[0])*248320
    a[2]=15.
    (d/"a").write_bytes(a.tobytes()+a.tobytes())
    b=a[:]
    b[2]=0
    b[200000]=15.
    (d/"b").write_bytes(a.tobytes()+b.tobytes())
    out=subprocess.check_output(["./cmp"],cwd=d,text=True)
    rows=list(csv.DictReader(io.StringIO(out)))
    assert len(rows)==4
    for r in rows[:2]:
        assert float(r["tvd"])==0 and float(r["top40_tvd"])==0 and int(r["top40_overlap"])==40
    for r in rows[2:]:
        z=math.exp(15/float(r["temperature"]))
        assert abs(float(r["tvd"])-(z-1)/(z+248319))<1.e-8
        assert int(r["alt_top1"])==200000 and int(r["ref_top1"])==2
        assert int(r["changed_cold"])==1 and int(r["changed_logits"])==2
        assert int(r["top40_overlap"])==39
print("PASS native comparator with known full distribution shift and cold-ID argmax change")
