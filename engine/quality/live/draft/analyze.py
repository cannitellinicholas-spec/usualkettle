#!/usr/bin/env python3
"""Audit a complete draft_probe, self_probe or external_probe JSONL file."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def analyze(raw, cases, cap, modes):
    data = defaultdict(dict)
    check(len(set(cases))==len(cases)>0 and len(set(modes))==len(modes)>0,"bad requested cases/modes")
    kind = None
    threads = None
    for line in raw.splitlines():
        r=json.loads(line)
        m,c=r["mode"],r["case"]
        check(c in cases and m in modes and c not in data[m],"unrequested or duplicate row")
        data[m][c]=r
        if threads is None:
            threads=r["threads"]
        check(threads==r["threads"] and threads>0,"thread mismatch")
        check(r["eog"] in (0,1),"invalid EOG status")
        check(r["gen_n"]==len(r["tokens"])==r["accepted"]+r["steps"] and r["steps"]>0,"bad token accounting")
        check(all(type(x) is int and 0<=x<248320 for x in r["tokens"]),"bad token ID")
        check(r["gen_n"]<=cap and (r["gen_n"]==cap or r["eog"]==1),"truncated case")
        check(0<=r["accepted"]<=r["proposed"] and (m!="none" or not r["proposed"]),"bad acceptance")
        check(all(math.isfinite(r[k]) and r[k]>=0 for k in ("prefill_s","decode_s","draft_s","target_s","tps")), "timing")
        check(0<r["draft_s"]+r["target_s"]<=r["decode_s"]*1.00001,"timing breakdown")
        check(math.isclose(r["tps"]*r["decode_s"],r["gen_n"],rel_tol=1e-6),"throughput mismatch")
        if "width_hist" in r:
            k="mtp"
            check(m in ("none","mtp","plain6","d16","d32","q4","q4x32","adaptive","adaptive32","staged","staged32","utility","utility32"),"unknown draft mode")
            check(r["head"]==0,"approximate target")
            h=r["width_hist"]
            check(len(h)==9 and min(h)>=0 and sum(h)==r["steps"] and sum(i*n for i,n in enumerate(h))==r["proposed"],"draft widths")
            check(0<=r["sam_accepted"]<=r["sam_proposed"]<=r["proposed"],"SAM accounting")
            check(0<=r["accepted"]-r["sam_accepted"]<=r["proposed"]-r["sam_proposed"],"MTP acceptance accounting")
            check(0<=r["mtp_steps"]<=r["mtp_calls"] and r["mtp_steps"]+r["sam_steps"]<=r["steps"],"MTP count")
            check(r["mtp_calls"]>=r["proposed"]-r["sam_proposed"],"unmeasured projection")
            check(m.startswith("staged") or r["sam_steps"]==0,"unexpected SAM")
            n=0 if m=="none" else 16384 if m=="d16" else 32768 if m.endswith("32") else 248320
            check(r["draft_head_rows"]==n and r["draft_head_q4"]==m.startswith("q4"),"draft matrix shape")
            size=n*(1152 if m.startswith("q4") else 1680) if m in ("plain6","q4","d16") or m.endswith("32") else 0
            check(size==r["extra_bytes"],"draft matrix bytes")
        elif "draft_positions" in r:
            k="self"
            check(r["draft_k"] in (0,1,2,4,8) and 1<=r["width"]<=8,"unsupported self-draft settings")
            check(m==("top"+str(r["draft_k"]) if r["draft_k"] else "none"),"wrong mode")
            check(r["draft_positions"]>=r["proposed"] and r["skipped"]==40*(8-r["draft_k"])*r["draft_positions"],"reduced-expert accounting")
        else:
            k="external"
            check(m in ("none","external","tiered","tiered_gate") and r["width"]==3,"unexpected external arm")
            check(min(r["id_mismatch"],r["special_mismatch"],r["rejected_unmapped"])>=0,"negative vocabulary counter")
            for a,b in (("source_steps","steps"),("source_proposed","proposed"),("source_accepted","accepted")):
                check(len(r[a])==4 and min(r[a])>=0 and sum(r[a])==r[b],"source totals")
            check(all(a<=b for a,b in zip(r["source_accepted"],r["source_proposed"])),"tier acceptance")
            check(r["source_proposed"][0]==0 and all(a<=b*r["width"] for a,b in zip(r["source_proposed"],r["source_steps"])),"bad proposal sources")
            check(r["deferred"]==sum(r["source_steps"][1:3]),"bad deferred counter")
            check(m.startswith("tiered") or r["deferred"]==0,"unexpected cache/SAM call")
            check(0<=r["skips"]<=r["source_steps"][0] and (m=="tiered_gate" or not r["skips"]),"unexpected gate")
            check(not r["native_simple"] or not r["id_mismatch"],"incompatible native vocabulary")
            check(m!="external" or r["source_steps"][3]>0,"no Qwen draft")
        if kind is None: kind=k
        check(kind==k,"mixed probes")
    check(set(data)==set(modes) and all(set(g)==set(cases) for g in data.values()),"incomplete arm")
    base="none" if "none" in data else "mtp"
    check(base in data, "missing reference")
    out={}
    for m,g in data.items():
        fields={"self":("width",),"external":("width","id_mismatch","special_mismatch"),
                "mtp":("draft_kv","mtp_max","prompt_n")}[kind]
        for c,r in g.items():
            check(all(r[key]==data[base][c][key] for key in fields),"unmatched profile")
        def total(key):
            return sum(r[key] for r in g.values())
        def sums(key):
            return [sum(a) for a in zip(*(r[key] for r in g.values()))]
        def changed(ref):
            drift={}
            for c,r in g.items():
                a,b=r["tokens"],data[ref][c]["tokens"]
                if a!=b:
                    drift[c]=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            return drift
        arm=dict(tokens=total("gen_n"),decode_tps=total("gen_n")/total("decode_s"),
                 with_prefill_tps=total("gen_n")/(total("decode_s")+total("prefill_s")),
                 steps=total("steps"),proposed=total("proposed"),accepted=total("accepted"),
                 target_s=total("target_s"),draft_s=total("draft_s"),
                 first_drift_vs_reference=changed(base))
        if kind=="mtp":
            arm.update(width_hist=sums("width_hist"),mtp_calls=total("mtp_calls"),
                       mtp_steps=total("mtp_steps"),sam_steps=total("sam_steps"),
                       sam_proposed=total("sam_proposed"),sam_accepted=total("sam_accepted"),
                       draft_head_bytes=next(iter(g.values()))["extra_bytes"])
            if "mtp" in data: arm["first_drift_vs_mtp"]=changed("mtp")
        elif kind=="self":
            arm.update(draft_positions=total("draft_positions"),skipped=total("skipped"))
        else:
            arm.update(source_steps=sums("source_steps"),source_proposed=sums("source_proposed"),
                       source_accepted=sums("source_accepted"),deferred=total("deferred"),
                       skips=total("skips"),sync_tokens=total("sync_tokens"),target_rollbacks=total("target_rollbacks"),
                       native_simple=all(r["native_simple"] for r in g.values()),
                       rejected_unmapped=total("rejected_unmapped"))
        out[m]=arm
    return dict(sha256=hashlib.sha256(raw).hexdigest(),family=kind,reference=base,threads=threads,
                scope="Instrumented KAT CPU replay. Equality on these samples alone cannot establish quality parity.",
                arms=out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("jsonl",type=Path)
    p.add_argument("tsv",type=Path)
    p.add_argument("modes")
    p.add_argument("cap",type=int)
    a=p.parse_args()
    cases=[l.split("\t",1)[0] for l in a.tsv.read_text().splitlines()]
    print(json.dumps(analyze(a.jsonl.read_bytes(),cases,a.cap,a.modes.split(",")),indent=2))
