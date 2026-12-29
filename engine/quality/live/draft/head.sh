#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 )); then echo "usage: head.sh MODEL CASES.tsv NEW_DIR [depth=4] [threads=4]" >&2;exit 2;fi
bin=$(cd "$(dirname "$0")" && pwd)/head_probe
export KETTLE_TWOSTAGE_HEAD=0 KETTLE_TWOSTAGE_HEAD_CLAMP=0 KETTLE_TWOSTAGE_HEAD_MARGIN=0
export KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768 KETTLE_TWOSTAGE_HEAD_STATS=1 KETTLE_TWOSTAGE_HEAD_MASKED=0
export KETTLE_TWOSTAGE_HEAD_FIRST=64 KETTLE_TWOSTAGE_HEAD_MAX_ROWS=4096 KETTLE_TWOSTAGE_HEAD_Z=6
unset KETTLE_TWOSTAGE_HEAD_MODE
python3 -B - "$bin" "$1" "$2" "$3" "${4:-4}" "${5:-4}" <<'PY'
from pathlib import Path
import hashlib, tempfile, subprocess, os, sys, csv, re
exe, model, cases, out = (Path(x).resolve() for x in sys.argv[1:5])
depth, threads = sys.argv[5:7]
out.mkdir()
def run(label,args,target,head=0,clamp=0):
    env=dict(os.environ,KETTLE_TWOSTAGE_HEAD=str(head),KETTLE_TWOSTAGE_HEAD_CLAMP=str(clamp))
    print("head",label,flush=True)
    with (out/(label+".log")).open("w") as err, (out/target).open("w") as stream:
        p=subprocess.run([exe]+args,stdout=stream,stderr=err,cwd=tmp,env=env)
    if p.returncode:
        print((out/(label+".log")).read_text()[-1200:],file=sys.stderr)
        sys.exit("head "+label+" exit "+str(p.returncode))
with tempfile.TemporaryDirectory(dir=out) as td:
    tmp=Path(td)
    run("capture",["capture",model,cases,depth,threads],"cases.txt")
    n=(tmp/"hidden.bin").stat().st_size//((248320+2048)*4)
    if n<1: raise ValueError("capture missing")
    for label,h,c in (("exact",0,0),("open",1,0),("clamp",1,1)):
        run(label,["native",model,threads],label+".csv",h,c)
        (tmp/"computed.bin").rename(tmp/(label+".bin"))
        if h:
            log=(out/(label+".log")).read_text()
            if not re.search(r"builds=[1-9]\d* .*tokens="+str(n)+r"\s+certified=",log):
                raise ValueError("missing native head execution in "+label+".log")
    with (out/"hashes.txt").open("w") as fp:
        for p in [cases,exe,*sorted(tmp.glob("*.bin"))]:
            digest=hashlib.sha256()
            with p.open("rb") as src:
                for piece in iter(lambda: src.read(2**20),b""):digest.update(piece)
            print(digest.hexdigest(),p.name,file=fp)
    for a,b in (("exact","open"),("exact","clamp"),("open","clamp")):
        name=a+"-"+b
        run(name,["compare",a+".bin",b+".bin"],name+".csv")
        with (out/(name+".csv")).open() as src: rows=list(csv.DictReader(src))
        if len(rows)!=2*n:raise ValueError("bad paired rows")
        rows=[r for r in rows if float(r["temperature"])==1]
        print(name,"positions",len(rows),"argmax_changes",sum(r["ref_top1"]!=r["alt_top1"] for r in rows),
              "mean_TVD",sum(float(r["tvd"]) for r in rows)/n,
              "mean_top40_TVD",sum(float(r["top40_tvd"]) for r in rows)/n,flush=True)
    run("centroid",["centroid",model,str(min(n,8))],"centroid.csv")
PY
