#!/usr/bin/env python3
"""Audit a route_probe execution against paired unmodified, instrumented control."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

def check(ok, message):
    if not ok:
        raise ValueError(message)

def audit(data, labels, modes, cap):
    rows = defaultdict(dict)
    check(len(labels)==len(set(labels))>0 and len(modes)==len(set(modes))>0, "empty or duplicate requested case/mode")
    for line in data.splitlines():
        r = json.loads(line)
        m, c = r["mode"], r["case"]
        check(isinstance(m,str) and m.count("-")==1,"bad mode")
        kind = m.split("-")[1]
        check(m in modes and c in labels and c not in rows[m], "unknown/duplicate row")
        check(m.split("-")[0] in ("sam","mtp") and kind in ("control","window","cover","mass","relax"),"unknown policy")
        check(r["gen_n"]==len(r["tokens"])==r["steps"]+r["accepted"]>0, "bad token counts")
        check(all(type(t) is int and 0<=t<248320 for t in r["tokens"]), "bad token id")
        check(0<r["gen_n"]<=cap and (r["eog"]==1 or r["gen_n"]==cap), "truncated case")
        check(r["head"]==0 and r["eog"] in (0,1), "bad profile")
        check(r["threads"]>0 and r["prompt_n"]>1 and r["draft_kv"] in ("q4_0","f16"),"invalid request")
        check(r["steps"]>0 and 0<=r["accepted"]<=r["proposed"], "bad accept count")
        check(r["router_layers"]==40*r["steps"] and r["slots"]==320*(r["steps"]+r["proposed"]), "incomplete routing")
        check(0<=r["wide_layers"]<=r["router_layers"] and r["wide_layers"]%40==0 and (r["wide_layers"]>0)==(r["proposed"]>0), "bad wide count")
        check(0<=r["skipped"]<r["slots"] and 0<r["after_union"]<=r["before_union"]<=r["slots"], "bad router counts")
        check(0<r["min_retained"]<=1 and 0<=r["mean_lost_mass"]<=1-r["min_retained"]+1e-8,"mass")
        check(0<=r["relaxed"]<=min(r["mismatches"],r["accepted"]),"bad relax count")
        if kind!="relax":
            check(r["relaxed"]==0, "unrequested relax")
        if kind in ("control","relax"):
            check(r["skipped"]==0 and r["after_union"]==r["before_union"], "changed full routing")
        if kind in ("cover","mass"):
            check(r["min_retained"]>=({"cover":.86,"mass":.90}[kind])-1e-8, "mass floor")
        if kind in ("cover","window"):
            check(r["before_union"]-r["after_union"]<=r["skipped"] and (r["wide_layers"] or not r["skipped"]), "wrong window routing")
        check(all(math.isfinite(r[k]) and r[k]>=0 for k in ("prefill_s","draft_s","target_s","decode_s","tps")), "invalid duration")
        check(0<r["target_s"]+r["draft_s"]<=r["decode_s"]*1.000001 and math.isclose(r["tps"]*r["decode_s"],r["gen_n"],rel_tol=1e-6), "timing mismatch")
        rows[m][c] = r
    check(set(rows)==set(modes) and all(set(v)==set(labels) for v in rows.values()), "incomplete run")
    out = {}
    for mode, cases in rows.items():
        engine, kind = mode.split("-")
        check(engine+"-control" in rows, "missing matched control")
        base = rows[engine+"-control"]
        def total(key, group=cases):
            return sum(r[key] for r in group.values())
        def tps(group):
            return total("gen_n",group)/total("decode_s",group)
        changed = {}
        for name,r in cases.items():
            check(all(r[k]==base[name][k] for k in ("threads","head","draft_kv","mtp_max","sam_max","prompt_n")), "unmatched profile")
            a,b = r["tokens"], base[name]["tokens"]
            if a!=b:
                changed[name] = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        changed_choices = total("skipped")+total("relaxed")
        out[mode] = dict(cases=len(cases), first_difference_0based=changed,
            observed=("control" if kind=="control" else "inactive" if not changed_choices else
                      "token drift" if changed else "matched this sample only"),
            tokens=total("gen_n"), decode_s=total("decode_s"), decode_tps=tps(cases),
            relative_to_control=tps(cases)/tps(base), accepted=total("accepted"),
            proposed=total("proposed"), relaxed=total("relaxed"), mismatches=total("mismatches"),
            wide_steps=total("wide_layers")//40, skipped=total("skipped"), slots=total("slots"),
            unique_reduction=1-total("after_union")/total("before_union"),
            min_retained=min(r["min_retained"] for r in cases.values()),
            mean_lost_mass=sum(r["slots"]*r["mean_lost_mass"] for r in cases.values())/total("slots"))
    return {"sha256":hashlib.sha256(data).hexdigest(),
            "scope":"Instrumented decode only. All modified policies can change outputs. No promotion.", "arms":out}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("jsonl",type=Path)
    ap.add_argument("tsv",type=Path)
    ap.add_argument("modes")
    ap.add_argument("cap",type=int)
    args=ap.parse_args()
    labels=[l.split("\t",1)[0] for l in args.tsv.read_text().splitlines()]
    print(json.dumps(audit(args.jsonl.read_bytes(),labels,args.modes.split(","),args.cap),indent=2))
