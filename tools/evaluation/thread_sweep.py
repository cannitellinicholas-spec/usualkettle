"""UK-210. Paired four/six thread sweep. Run on an idle, externally guarded CPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True)
    ap.add_argument("--cores",required=True,help="Six comma-separated logical CPU IDs on distinct physical cores")
    ap.add_argument("--binary",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    cores=args.cores.split(",")
    if len(cores)!=6 or len(set(map(int,cores)))!=6:
        ap.error("expected six unique IDs")
    bench=Path(args.binary).resolve(strict=True)
    rows=[]
    output=Path(args.output)
    with output.open("x"):
        pass
    for i in range(6):
        for threads in ((4,6) if i%2==0 else (6,4)):
            env={k:v for k,v in os.environ.items() if not k.startswith(("KETTLE_","LLAMA_","GGML_","LD_"))}
            env["LD_LIBRARY_PATH"]=str(bench.parent)
            cmd=["taskset","-c",",".join(cores[:threads]),str(bench),"-m",args.model,
                 "-ngl","0","-t",str(threads),"--poll","0","-fa","on","-ctk","q4_0",
                 "-ctv","q4_0","-p","128","-n","32","-r","3","-o","json"]
            raw=json.loads(subprocess.check_output(cmd,env=env,timeout=90))
            if len(raw)!=2 or any(r["n_threads"]!=threads or len(r["samples_ns"])!=3 or r["n_gpu_layers"] for r in raw):
                raise RuntimeError("unexpected result")
            entry=dict(pair=i,threads=threads,pp=raw[0]["avg_ts"],tg=raw[1]["avg_ts"],
                       pp_ns=raw[0]["samples_ns"],tg_ns=raw[1]["samples_ns"])
            rows.append(entry)
            print(i,threads,round(entry["pp"],2),round(entry["tg"],2),flush=True)
            output.write_text(json.dumps(dict(model=Path(args.model).name,cores=cores,rows=rows),indent=2)+"\n")
if __name__=="__main__":
    main()
