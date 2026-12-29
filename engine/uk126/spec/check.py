#!/usr/bin/env python3
"""Audit spec_probe JSONL files. Times are exploratory CPU timings, never a promotion decision."""
import argparse, hashlib, json, math, sys
from pathlib import Path

def check(test, msg):
    if not test:
        raise ValueError(msg)

def summarize(folder, ref="baseOff", cases=("code","copy","logic"), cap=32, ref_head=0):
    rows, invalid, hashes = {}, [], {}
    for path in sorted(folder.glob("*.jsonl")):
        name=path.stem
        data=path.read_bytes()
        hashes[path.name]=hashlib.sha256(data).hexdigest()
        if not data.strip():invalid.append(f'{path.name} empty profile')
        for num, line in enumerate(data.splitlines(), start=1):
            try:
                r=json.loads(line)
                key=(name,r["mode"])
                label=r["case"]
                check(label in cases, "unknown case")
                check(label not in rows.get(key,{}), "duplicate case")
                check(r["gen_n"]==len(r["tokens"])==r["steps"]+r["accepted"]>0, "token count")
                check(all(type(x) is int and x>=0 for x in r["tokens"]),"invalid id")
                check(r["gen_n"]<=cap and (r["gen_n"]==cap or r["eog"]==1),"early exit")
                check(0<=r["accepted"]<=r["proposed"],"accept count")
                check(r["steps"]>0 and (r["mode"]!="none" or r["proposed"]==0),"steps/proposals")
                check(all(math.isfinite(r[k]) and r[k]>=0 for k in ["prefill_s","decode_s","target_s","draft_s","tps"]), "time")
                check(0<r["target_s"]+r["draft_s"]<=r["decode_s"]*1.00001, "time accounting")
                check(r["decode_s"]>0 and math.isclose(r["tps"],r["gen_n"]/r["decode_s"],rel_tol=1e-6), "bad tps")
                rows.setdefault(key,{})[label]=r
            except (ValueError, TypeError, KeyError) as ex:
                invalid.append(f"{path.name}:{num} {ex}")
    def total(rs,k):return sum(r[k] for r in rs.values())
    def tps(rs):return total(rs,"gen_n")/total(rs,"decode_s")
    def drift(rs,ctrl):
        if set(ctrl)!=set(rs):
            return {"status":"unpaired"}
        differences={}
        for c, r in rs.items():
            a,b=r["tokens"],ctrl[c]["tokens"]
            check(r["prompt_n"]==ctrl[c]["prompt_n"],"prompt length mismatch")
            if a!=b:
                i=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
                differences[c]=dict(index=i,actual=a[i:i+1],control=b[i:i+1])
        result={"status":"drift" if differences else "match","first_mismatches":differences}
        if not differences:
            result["paired_decode_ratio"]=tps(rs)/tps(ctrl)
            result["paired_total_ratio"]=(total(ctrl,"decode_s")+total(ctrl,"prefill_s"))/(total(rs,"decode_s")+total(rs,"prefill_s"))
        return result
    summaries=[]
    for (name,mode),rs in sorted(rows.items()):
        if set(rs)!=set(cases):invalid.append(f"{name}/{mode} missing {sorted(set(cases)-set(rs))}")
        proposed,accepted,steps=[total(rs,k) for k in ["proposed","accepted","steps"]]
        heads=set(r["head"] for r in rs.values())
        if len(heads)!=1 or (name==ref and heads!={ref_head}):invalid.append(f"{name}/{mode} unexpected head")
        summaries.append(dict(profile=name,mode=mode,head=sorted(heads),cases=len(rs),steps=steps,
            proposed=proposed,accepted=accepted,acceptance=(accepted/proposed if proposed else None),
            gen_n=total(rs,"gen_n"),decode_tps=tps(rs),decode_s=total(rs,"decode_s"),
            total_tps=total(rs,"gen_n")/(total(rs,"decode_s")+total(rs,"prefill_s")),
            case_tps={c:r["tps"] for c,r in rs.items()},
            vs_greedy_off=drift(rs, rows.get((ref,"none"),{})),
            vs_greedy_same=drift(rs,rows.get((name,"none"),{})),
            vs_mode_off=drift(rs,rows.get((ref,mode),{}))))
    if ref_head:
        for group in summaries:
            for key in ("vs_mode_off", "vs_greedy_off"):
                group[key.replace("_off","_control")]=group.pop(key)
    if not rows.get((ref,"none")):invalid.append("absent control")
    return {"issues":invalid,"sha256":hashes,"profiles":summaries}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ref-head",type=int,choices=(0,1),default=0)
    p.add_argument("--ref",default="baseOff")
    p.add_argument("--prompts",type=Path,default=Path(__file__).with_name("short.tsv"))
    p.add_argument("--cap",type=int,default=32)
    a=p.parse_args()
    result=summarize(a.folder,a.ref,[line.split("\t")[0] for line in a.prompts.read_text().splitlines()],a.cap,a.ref_head)
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(bool(result["issues"]))
