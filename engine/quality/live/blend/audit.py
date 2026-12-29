"""Validate one M06 blend process via its native head and UK-062 counters."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy

ROOT=Path(__file__).resolve().parent.parent.parent

def require(ok,why):
    if not ok: raise ValueError(why)

def verify(data,log,modes,labels):
    require(len(labels)==len(set(labels))==8 and "mtp" in modes and
            set(modes)<=set(("mtp","adaptive32","d32","utility")) and len(set(modes))>=2,"bad grid")
    raw=[json.loads(s) for s in data.splitlines()]
    require(len(raw)==len(modes)*len(labels),"incomplete rows")
    rows=[]
    ntarget=0
    nfull=0
    ncompact=0
    for i,mode in enumerate(modes):
        group=raw[8*i:8*i+8]
        compact=mode in ("d32","adaptive32")
        require([r["case"] for r in group]==labels,"case grid or order")
        for j,r in enumerate(group):
            require(r["mode"]==mode and i==r["arm"],"arm order")
            require(r["threads"]==6 and r["batch_threads"]==7 and r["cache"]=="qq" and r["draft_kv"]=="f16" and
                    r["head"]==r["backend_sampling"]==r["r8"]==1 and r["mtp_max"]==3,"profile")
            require(r["prompt_n"]==raw[j]["prompt_n"]>1 and
                    r["gen_n"]==len(r["tokens"])==r["steps"]+r["accepted"] and
                    0<r["gen_n"]<=48 and (r["gen_n"]==48 or r["eog"]==1),"length")
            require(all(type(t) is int and 0<=t<248320 for t in r["tokens"]),"token id")
            require(0<=r["accepted"]<=r["proposed"]<=r["before_trim"]<=r["mtp_calls"]<=3*r["steps"]
                    and r["proposed"]>0,"draft counts")
            require(r["draft_head_rows"]==(32768 if compact else 248320) and
                    r["extra_bytes"]==(55050240 if compact else 0),"draft matrix")
            require(0<=r["utility_trimmed"]<=r["before_trim"]-r["proposed"] and
                    0<=r["utility_measured"]<=r["steps"] and 0<=r["overlap_samples"]<=r["steps"] and
                    0<=r["mean_overlap"]<=1,"controller")
            if mode!="utility":
                require(r["utility_measured"]==r["utility_trimmed"]==r["overlap_samples"]==0 and
                        r["before_trim"]==r["proposed"],"unrequested utility")
            h=r["width_hist"]
            require(len(h)==4 and min(h)>=0 and sum(h)==r["steps"] and
                    sum(k*n for k,n in enumerate(h))==r["proposed"],"draft widths")
            require(all(math.isfinite(r[k]) and r[k]>=0 for k in ("load_s","prefill_s","decode_s","draft_setup_s","draft_s","target_s","tps")) and
                    0<r["target_s"]+r["draft_s"]<=r["decode_s"]*1.000001 and
                    math.isclose(r["gen_n"],r["decode_s"]*r["tps"],rel_tol=1e-6),"timing")
            ntarget+=r["steps"]+r["proposed"]
            if compact:ncompact+=r["mtp_calls"]
            else:nfull+=r["mtp_calls"]
        rows.append(group)
    require("blend_probe:" not in log,"failed execution")
    require(re.findall(r'^blend arm (\d+) (\w+)$',log,re.M)==[(str(i),m) for i,m in enumerate(modes)],"arm markers")
    active=re.findall(r'\[kettle-twostage-head\] builds=(\d+) .*?tokens=(\d+) certified=(\d+) fallbacks=(\d+) .*hot_rows=32768',log)
    require(len(active)==1,"no unique native head summary")
    builds,total,certified,fallbacks=map(int,active[0])
    require(builds==1 and total==ntarget+nfull and 0<certified<=total and certified+fallbacks==total,
            f"head coverage mismatch, observed {total}, expected {ntarget}+{nfull}")
    require("[uk062] opt_in=1 mode=2" in log and
            re.search(r"\[uk062\] slices=[1-9]\d* bytes=[1-9]\d* direct_routes=\d+ grouped_routes=[1-9]\d*",log),"no R8 evidence")
    return rows,dict(head_calls=total,target_positions=ntarget,stock_draft_positions=nfull,compact_draft_positions=ncompact,
                     certified=certified,fallbacks=fallbacks)

def summarize(rows,grade,r10):
    base=next(g for g in rows if g[0]["mode"]=="mtp")
    def compare(group,other):
        changed={}
        for a,b in zip(group,other):
            require(a["case"]==b["case"],"unmatched control")
            x,y=a["tokens"],b["tokens"]
            if x!=y:
                changed[a["case"]]=next((j for j,(t,u) in enumerate(zip(x,y)) if t!=u),min(len(x),len(y)))
        return changed
    out=[]
    for g in rows:
        def total(k):return sum(r[k] for r in g)
        fail={r["case"]:grade(r["case"],r["text"]) for r in g if grade(r["case"],r["text"])!="pass"}
        info=dict(arm=g[0]["arm"],mode=g[0]["mode"],tokens=total("gen_n"),decode_tps=total("gen_n")/total("decode_s"),
                  with_prefill_tps=total("gen_n")/(total("decode_s")+total("prefill_s")),
                  prefill_s=total("prefill_s"),decode_s=total("decode_s"),setup_s=g[0]["draft_setup_s"],
                  accepted=total("accepted"),proposed=total("proposed"),mtp_calls=total("mtp_calls"),
                  widths=[sum(a) for a in zip(*(r["width_hist"] for r in g))],
                  measured=total("utility_measured"),trimmed=total("utility_trimmed"),
                  calibration_positions_removed=total("before_trim")-total("proposed")-total("utility_trimmed"),
                  overlaps=total("overlap_samples"),passes=len(g)-len(fail),fail=fail,
                  first_difference_vs_stock=compare(g,base))
        if r10:info["first_difference_vs_r10"]=compare(g,r10)
        out.append(info)
    return out

def audit(path,modes,r10_path=None):
    grader=runpy.run_path(str(ROOT/"check.py"))
    data=path.read_bytes()
    log=path.with_suffix(".log").read_text(errors="replace")
    labels=list(grader["prompts"])
    rows,counts=verify(data,log,modes,labels)
    ref=None
    if r10_path is not None:
        ref=[r for r in map(json.loads,r10_path.read_bytes().splitlines()) if r["arm"]==0]
        require([r["case"] for r in ref]==labels and all(r["mode"]=="mtp" and r["threads"]==6 and r["head"]==1 for r in ref),"r10 grid")
    return dict(sha256=hashlib.sha256(data).hexdigest(),counts=counts,arms=summarize(rows,grader["grade"],ref))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("jsonl",type=Path)
    parser.add_argument("modes")
    parser.add_argument("--r10",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.jsonl,args.modes.split(","),args.r10),indent=2))
