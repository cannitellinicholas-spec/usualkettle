"""Recreate UK-082 fit-only ordering for the original d2t_shortlist.py fallback."""
import collections, csv, hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
with p.open() as src:
    f = collections.Counter(int(r["next"]) for r in csv.DictReader(src) if r["split"]=="fit")
if len(f)!=128 or sum(f.values())!=214:
    raise ValueError("expected 214 fit tokens with 128 distinct IDs")
print("// fit only. fixed.scores.csv sha256",hashlib.sha256(p.read_bytes()).hexdigest())
print("constexpr int fit_order[]={"+",".join(str(i) for i,_ in f.most_common())+"};")
