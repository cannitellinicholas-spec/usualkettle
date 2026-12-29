#!/usr/bin/env python3
"""Static checks on bounded generated fragments. Never execute generated code."""
import argparse,ast,hashlib,json,sys
from collections import Counter
from pathlib import Path
def tree(s):
    try:return ast.dump(ast.parse(s),include_attributes=False)
    except (SyntaxError,ValueError):return None
def audit(path,prompts):
    raw=path.read_bytes()
    questions={a:b.replace("\\n","\n") for a,b in [s.split("\t",1) for s in prompts.read_text().splitlines()]}
    prefix=questions["copy"].split("Answer:\n")[1]
    wanted=next(s for s in questions["copy"].splitlines() if s.startswith("alpha = "))
    goldcode=questions["code"]+"if x in seen:\n            return x\n        seen.add(x)\n    return None\n"
    if not tree(goldcode) or not tree(wanted):raise ValueError("unknown prompt")
    rows={};counts=Counter()
    for line in raw.splitlines():
        r=json.loads(line);profile=Path(r["profile"]).stem
        key=(profile,r["mode"])
        if r["case"] not in ("copy","code"):continue
        slot=rows.setdefault(key,dict(profile=profile,mode=r["mode"]))
        if r["case"] in slot:raise ValueError("duplicate fragment")
        if r["case"]=="copy":
            v=(prefix+r["text"]).split("\n",1)[0]
            slot["copy"]=dict(first_line=v,verbatim=v==wanted,ast_equal=tree(v)==tree(wanted))
            counts["first_line_ast_match" if tree(v)==tree(wanted) else "first_line_ast_mismatch"]+=1
        else:
            code=questions["code"]+r["text"]
            fn=code.split("\n\ndef ",1)[0]
            slot["code"]=dict(duplicate_function_header="\n\ndef " in code,first_function_ast_equal=tree(fn)==tree(goldcode))
            counts["first_function_ast_match" if tree(fn)==tree(goldcode) else "first_function_ast_mismatch"]+=1
    if not rows or not all("copy" in d and "code" in d for d in rows.values()):raise ValueError("incomplete pair")
    return {"scope":"Static AST checks on the first reconstructed copy line and code function only. Extra text, full task quality and mathematical reasoning are unscored.",
        "input_sha256":hashlib.sha256(raw).hexdigest(),"reference_copy":wanted,"counts":counts,"rows":list(rows.values())}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("path",type=Path)
    p.add_argument("--prompts",type=Path,default=Path(__file__).resolve().parent.parent/"spec"/"short.tsv")
    a=p.parse_args()
    print(json.dumps(audit(a.path,a.prompts),indent=2))
