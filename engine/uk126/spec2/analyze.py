#!/usr/bin/env python3
"""Inspect exact-token deltas and alternative margins in a single generated trace."""
import argparse, json, math, sys
from pathlib import Path
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"spec"))
from check import summarize,check

def analyze(folder,ref,cases,cap):
    totals=summarize(folder,ref,cases,cap)
    rows={}
    for fname in sorted(folder.glob("*.jsonl")):
        for line in fname.read_text().splitlines():
            r=json.loads(line)
            tag=f'{fname.stem}/{r["mode"]}/{r["case"]}'
            check(len(r["rival"])==len(r["margin"])==len(r["tokens"]),tag+" margin width")
            check(all(x!=y for x,y in zip(r["tokens"],r["rival"])),tag+" wrong rival")
            check(all(math.isfinite(x) and (x>=0 or x==-1) for x in r["margin"]),tag+" invalid margin")
            check(len(r["blocks"])==len(r["first_draft"])==r["steps"],tag+" blocks")
            check(sum(r["blocks"])==r["proposed"]+r["steps"],tag+" block counts")
            check(all(1<=b<=1+r["rollback"] for b in r["blocks"]),tag+" rollback budget")
            check(all((i==-1)==(b==1) for b,i in zip(r["blocks"],r["first_draft"])),tag+" draft ids")
            rows[fname.stem,r["mode"],r["case"]]=r
    for item in totals["profiles"]:
        for key,profile,mode in [("vs_greedy_off",ref,"none"),("vs_greedy_same",item["profile"],"none"),
                                 ("vs_mode_off",ref,item["mode"])]:
            for c,diff in item[key].get("first_mismatches",{}).items():
                a,b=rows[item["profile"],item["mode"],c],rows[profile,mode,c]
                i=diff["index"]
                if i<min(a["gen_n"],b["gen_n"]):
                    for name,s in [("actual",a),("control",b)]:
                        diff[name+"_rival"]=s["rival"][i]
                        diff[name+"_gap"]=s["margin"][i]
                    diff["same_two_swapped"]=a["tokens"][i]==b["rival"][i] and a["rival"][i]==b["tokens"][i]
        group=[r for (n,m,c),r in rows.items() if n==item["profile"] and m==item["mode"]]
        item["proposals_per_case"]={r["case"]:r["proposed"] for r in group}
        item["accepted_per_case"]={r["case"]:r["accepted"] for r in group}
        item["eog_cases"]=[r["case"] for r in group if r["eog"]]
        item["max_block"]=max(max(r["blocks"]) for r in group)
    return totals
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--ref",default="baseOff")
    parser.add_argument("--prompts",type=Path,default=here/"edit.tsv")
    parser.add_argument("--cap",type=int,default=32)
    opt=parser.parse_args()
    cases=[s.split("\t")[0] for s in opt.prompts.read_text().splitlines()]
    report=analyze(opt.folder,opt.ref,cases,opt.cap)
    print(json.dumps(report,indent=2,allow_nan=False))
    sys.exit(bool(report["issues"]))
