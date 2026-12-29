from pathlib import Path
import json, sys
folder=Path(__file__).resolve().parent
prompts=dict(s.split("\t",1) for s in (folder.parent.parent/"spec"/"short.tsv").read_text().splitlines())
rows={(r["case"],r["mode"]):r for r in map(json.loads,Path(sys.argv[1]).read_text().splitlines())}
for kind,mode in [("logic","mtp"),("copy","hybrid")]:
    base=rows[kind,"none"]
    alt=rows[kind,mode]
    assert base["head"]==alt["head"]==0
    a,b=base["tokens"],alt["tokens"]
    i=next(j for j,(x,y) in enumerate(zip(a,b)) if x!=y)
    assert i%4==3 and i>=3 and i+3<=len(a)
    print(kind,base["prompt_n"],i,b[i],*a[:i+3],prompts[kind],sep="\t")
