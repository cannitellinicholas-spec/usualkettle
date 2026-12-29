"""CPU-only alternating llama-bench runs. Requires three isolated executable paths and an external thermal and memory guard."""
import argparse
import hashlib
import tempfile
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time


def summary(rows):
    out = {}
    for phase in ("pp", "tg"):
        out[phase] = {}
        for name in ("reference", "v20", "v25"):
            batch = [row for row in rows if row["binary"] == name and row["phase"] == phase]
            speeds = [row["avg_ts"] for row in batch]
            out[phase][name] = {"median_ts": statistics.median(speeds), "min_ts": min(speeds),
                                "max_ts": max(speeds), "runs": len(speeds)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ["model", "reference", "v20", "v25", "cores", "output"]:
        ap.add_argument("--"+flag, required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--blocks", type=int, choices=[2, 3, 6], default=6)
    ap.add_argument("--pp", type=int, default=128)
    ap.add_argument("--tg", type=int, default=32)
    args = ap.parse_args()
    if args.repeat < 3 or args.pp < 1 or args.tg < 1:
        ap.error("Use at least three repetitions with positive token counts")
    candidates = {name: Path(getattr(args, name)).resolve(strict=True) for name in ("reference", "v20", "v25")}
    model = Path(args.model).resolve(strict=True)
    dest = Path(args.output)
    if dest.exists() or dest.is_symlink():
        ap.error("choose a new output file")
    digest = hashlib.sha256()
    with model.open("rb") as src:
        for buf in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(buf)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".partial", delete=False) as fp:
        partial = Path(fp.name)
    print("Intermediate samples", partial, flush=True)
    order = ["reference", "v20", "v25"]
    orders = [order, order[::-1]] if args.blocks == 2 else [order[i:] + order[:i] for i in range(3)]
    if args.blocks == 6:
        orders += [block[::-1] for block in orders]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("KETTLE_", "GGML_", "LLAMA_", "LD_"))}
    rows = []
    data = {"model_sha256": digest.hexdigest(), "model": model.name, "model_bytes": model.stat().st_size, "os": platform.system(),
            "architecture": platform.machine(), "cpu_set": args.cores, "order": orders, "rows": rows}
    shared = ["-ngl","0","-t","4","--poll","0","-fa","on","-ctk","q4_0","-ctv","q4_0",
              "-p",str(args.pp),"-n",str(args.tg),"-r",str(args.repeat),"-o","json"]
    data["flags"] = shared
    for block, sequence in enumerate(orders):
        for name in sequence:
            bench = candidates[name]
            env["LD_LIBRARY_PATH"] = str(bench.parent)
            cmd = ["taskset", "-c", args.cores, str(bench), "-m", str(model)] + shared
            start = time.monotonic()
            run = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=300)
            if run.returncode:
                raise SystemExit(f"{name} failed {run.returncode} {run.stderr[-900:]}")
            results = json.loads(run.stdout)
            if len(results)!=2 or [(r["n_prompt"], r["n_gen"]) for r in results] != [(args.pp,0),(0,args.tg)]:
                raise RuntimeError("unexpected workload")
            for phase, raw in zip(("pp","tg"),results):
                if raw["n_threads"]!=4 or raw["n_gpu_layers"]!=0 or raw["avg_ts"]<=0:
                    raise RuntimeError("invalid sample")
                entry = {key:raw[key] for key in ("avg_ts","stddev_ts","samples_ns","samples_ts","n_prompt",
                          "n_gen","model_size","model_n_params","n_threads","n_gpu_layers","cpu_info","type_k","type_v") if key in raw}
                if len(entry.get("samples_ns",[]))!=args.repeat:raise RuntimeError("missing repetitions")
                rows.append(dict(entry, block=block, binary=name, phase=phase))
            print(block,name,*[round(r["avg_ts"],2) for r in results],round(time.monotonic()-start,2),flush=True)
            partial.write_text(json.dumps(data,indent=2))
    data["summary"] = summary(rows)
    partial.write_text(json.dumps(data, indent=2)+"\n")
    os.link(partial, dest)
    partial.unlink()


if __name__ == "__main__":
    main()
