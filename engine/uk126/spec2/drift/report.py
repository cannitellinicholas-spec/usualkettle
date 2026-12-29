#!/usr/bin/env python3
"""Check and summarize a fresh fixed-prefix logit audit. No model access."""
import argparse, hashlib, json, math, sys
from pathlib import Path
ORDER=("original","serial3","serial3_nextn","futureA","futureB","bulk4","final4","bulk4_rs0","bulk2")
CASES=("logic","copy")
def check(ok,why):
    if not ok: raise ValueError(why)

def read_rows(raw):
    data={}
    for line in raw.splitlines():
        r=json.loads(line)
        key=(r["case"],r["mode"])
        check(key not in data and key[0] in CASES and key[1] in ORDER, f"{key} unexpected")
        check(r["index"]=={"logic":11,"copy":7}[key[0]],f"{key} wrong index")
        check(r["rollback"]==(0 if key[1] in ("original","bulk4_rs0") else 3),f"{key} rollback")
        check(r["nextn"]==(key[1] not in ("original","serial3","bulk4_rs0")),f"{key} nextn")
        for mark in ("focus","after"):
            x=r[mark]
            check(0<=x["top"]<r["vocab"] and 0<=x["second"]<r["vocab"] and x["top"]!=x["second"],f"{key} top2")
            check(math.isfinite(x["margin"]) and x["margin"]>=0,f"{key} margin")
            for baseline,mode in [("vs_original","original"),("vs_serial3_nextn","serial3_nextn"),("vs_futureA","futureA")]:
                metrics=x[baseline]
                if ORDER.index(mode)>ORDER.index(key[1]):
                    check(metrics is None,f"{key} premature comparison")
                    continue
                check(0<=metrics["changed"]<=r["vocab"],f"{key} changed")
                check(0<=metrics["rms"]<=metrics["max_abs"]+1e-9 and math.isfinite(metrics["max_abs"]),f"{key} distance")
                check((metrics["changed"]==0)==(metrics["max_abs"]==0),f"{key} inconsistent equality")
                if mode==key[1]:
                    check(metrics["changed"]==0,f"{key} nonzero self comparison")
        data[key]=r
    return data

def summary(raw):
    data=read_rows(raw)
    issues=[];results=[]
    for kind in CASES:
        row={"case":kind}
        missing=[mode for mode in ORDER if (kind,mode) not in data]
        if missing:issues.append(f"{kind} missing {missing}")
        if (kind,"original") not in data:continue
        ref=data[kind,"original"]
        row.update(index=ref["index"],greedy=ref["focus"]["gold"],alternative=ref["focus"]["other"])
        row["control_reproduced"]=all(ref[x]["top"]==ref[x]["gold"] for x in ("focus","after"))
        if not row["control_reproduced"]:issues.append(f"{kind} serial control differs from original")
        present=[mode for mode in ORDER if mode not in missing]
        row["reproduces_alternative"]=[m for m in present if data[kind,m]["focus"]["top"]==row["alternative"]]
        row["signed_greedy_minus_alternative"]={m:data[kind,m]["focus"]["gold_minus_other"] for m in present}
        row["serial_recurrent_max_abs"]={m:data[kind,m]["focus"]["vs_original"]["max_abs"] for m in ("serial3","serial3_nextn") if m in present}
        if "futureB" in present:
            for mark,label in (("focus","future_changed_at_anchor"),("after","future_changed_after_trim")):
                row[label]=data[kind,"futureB"][mark]["vs_futureA"]
            row["rollback_vs_serial_after"]=data[kind,"futureA"]["after"]["vs_serial3_nextn"]
            row["anchor_batch_vs_serial"]=data[kind,"futureA"]["focus"]["vs_serial3_nextn"]
        results.append(row)
    return {"sha256":hashlib.sha256(raw).hexdigest(),"trials":len(data),"issues":issues,"cases":results}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    result=summary(parser.parse_args().input.read_bytes())
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(bool(result["issues"]))
